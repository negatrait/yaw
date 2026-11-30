"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import dspy
import fastmcp
import filelock
import numpy as np
import pytest
from dspy.utils.exceptions import DSPyError
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from numpy.typing import NDArray

import yaw.runtime as yaw_runtime
import yaw.runtime.queries as rt_queries
import yaw.runtime.scout as rt_scout
import yaw.runtime.state as rt_state
from tests.wire_replay import DEFAULT_TOPICS, make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawConfig, YawRuntimeError, make_raw_rel_path, redact_secrets, require_path
from yaw.pipeline import DspyBatchEmbedder
from yaw.qa import aask_runtime, build_qa_agent, make_qa_tools
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    dump_recall_json,
    format_recall_text,
    hydrate_chunk_ids,
    open_readonly_db,
)
from yaw.runtime import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    acquire_daemon_control,
    aexpand_neighbors_payload,
    alexical_grep_payload,
    aread_chunk_payload,
    arecall_payload,
    call_on_loop,
    control_token_path,
    get_retrieval_index,
    get_status,
    list_wiki_entries,
    prepare_scout_context,
    read_db_chunk_count,
    read_wiki_entry,
    reload_retrieval_index,
    reload_scout_predictor,
    resolve_program_path,
    resolve_scout_path,
    runtime_lifespan,
    snapshot_status,
    sync_embed_concurrency_limit,
    wait_for_scout_idle,
    wait_ready_async,
    write_wiki_and_sync,
)
from yaw.wiki import build_scout_predictor, create_lm, lint_wiki, should_queue_scout


def _cfg(root: Path, **overrides: Any) -> YawConfig:
    defaults: dict[str, Any] = {"chunk_size": 140, "chunk_overlap": 20, "min_chunk_size": 20, "queue_maxsize": 32}
    defaults.update(overrides)
    return make_test_config(root, **defaults)


def test_fastmcp_gate_and_runtime_module_isolation(tmp_path: Path) -> None:
    assert fastmcp.__version__
    mcp = FastMCP("yaw")
    app = mcp.http_app(path="/mcp")
    assert callable(app)
    assert ToolError is not None and ToolAnnotations is not None

    rt_dir = Path(__file__).resolve().parent.parent / "yaw" / "runtime"
    rt_files = sorted(rt_dir.glob("*.py"))
    assert rt_files
    src = "\n".join(p.read_text(encoding="utf-8") for p in rt_files)
    class_names = {
        node.name
        for p in rt_files
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"), filename=str(p)))
        if isinstance(node, ast.ClassDef)
    }
    assert class_names == {"YawRuntime"}
    for retired in (
        "win32_stop_event_name",
        "signal_stop_event",
        "PRAGMA data_version",
        "index_data_version",
        "probe_conn",
        "yaw-win32-stop-waiter",
        "yaw-ready-waiter",
        "ThreadPoolExecutor",
    ):
        assert retired not in src

    cfg = _cfg(tmp_path)
    lm = create_lm(cfg)
    assert type(lm) is dspy.LM
    assert lm.model == f"yaw-openai/{cfg.qa_model}"
    assert lm.supports_function_calling
    assert lm.model_type == "chat"
    assert lm.cache is False
    assert lm.kwargs.get("temperature") == 1.0


def test_empty_corpus_precedence_filelock_and_lifecycle(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None and cfg.status_path is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    assert read_db_chunk_count(cfg.db_path) == 0

    embed_calls: list[list[str]] = []

    def tracked_embed(texts: list[str]) -> NDArray[np.float32]:
        embed_calls.append(list(texts))
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            embed_fn=tracked_embed,
            lm=create_lm(cfg),
        ) as rt:
            # Second runtime on same workspace lock_path must fail immediately with BUSY
            with pytest.raises(YawRuntimeError) as exc_lock:
                async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=tracked_embed, lm=None):
                    pass
            assert exc_lock.value.code == "BUSY"

            st = get_status(rt)
            assert st.lifecycle == "ready"
            assert st.provider_ready is True
            assert st.num_chunks == 0
            assert st.pid == os.getpid()
            assert cfg.status_path is not None and cfg.status_path.is_file()
            disk_st = json.loads(cfg.status_path.read_text(encoding="utf-8"))
            assert disk_st["lifecycle"] == "ready"
            assert disk_st["num_chunks"] == 0

            # Empty ready corpus: arecall_payload returns {"results": []}, aask_runtime raises EMPTY_INDEX
            probe_count = len(embed_calls)
            assert await arecall_payload(rt, "anything", top_k=5) == {"results": []}
            assert format_recall_text({"results": []}) == "No matching passages found."
            assert json.loads(dump_recall_json({"results": []})) == {"results": []}
            assert len(embed_calls) == probe_count
            with pytest.raises(YawRuntimeError) as exc_empty:
                await aask_runtime(rt, "What happened?")
            assert exc_empty.value.code == "EMPTY_INDEX"

            # Validation precedence: INVALID_INPUT wins BEFORE NOT_READY and SHUTTING_DOWN
            rt.lifecycle = "starting"
            bad_queries: list[Any] = ["", "   ", 123]
            for bad_q in bad_queries:
                with pytest.raises(YawRuntimeError) as exc_inp:
                    await arecall_payload(rt, bad_q)
                assert exc_inp.value.code == "INVALID_INPUT"
            bad_top_ks: list[Any] = [True, False, 0, 21, "5", 5.0]
            for bad_k in bad_top_ks:
                with pytest.raises(YawRuntimeError) as exc_k:
                    await arecall_payload(rt, "valid", top_k=bad_k)
                assert exc_k.value.code == "INVALID_INPUT"
            with pytest.raises(YawRuntimeError) as exc_nr:
                await arecall_payload(rt, "valid query")
            assert exc_nr.value.code == "NOT_READY"
            rt.lifecycle = "ready"

        assert not rt.file_lock.is_locked
        assert rt.lifecycle == "stopped"
        with pytest.raises(YawRuntimeError) as exc_inp_stopped:
            await arecall_payload(rt, "   ")
        assert exc_inp_stopped.value.code == "INVALID_INPUT"
        with pytest.raises(YawRuntimeError) as exc_sd:
            await arecall_payload(rt, "valid query")
        assert exc_sd.value.code == "SHUTTING_DOWN"

        # Restarting after exit acquires lock cleanly
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=tracked_embed, lm=create_lm(cfg)
        ) as rt2:
            assert get_status(rt2).lifecycle == "ready"

    asyncio.run(_run())


def test_live_reactive_swap_maxp_idle_noop_and_unlocked_inference(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)

    multi_text = "\n\n".join(
        f"Stage {k}: " + " ".join(f"Orbital booster valve item {k}_{j}." for j in range(1, 6)) for k in range(1, 8)
    )
    (corpus_root / "multi.json").write_text(
        json.dumps({"title": "Booster Manual", "text": multi_text}),
        encoding="utf-8",
    )
    (corpus_root / "booster_backup.md").write_text(
        "# Booster Backup\nOrbital booster backup valve specification for emergency shutoff.\n",
        encoding="utf-8",
    )

    entered_embed = threading.Event()
    release_embed = threading.Event()
    gate_enabled = threading.Event()

    def gated_embed(texts: list[str]) -> NDArray[np.float32]:
        if gate_enabled.is_set() and any("gateprobe" in t for t in texts):
            entered_embed.set()
            assert release_embed.wait(timeout=5.0)
        return topic_embed(texts)

    threads_before = {t.ident for t in threading.enumerate()}

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=False, embed_fn=gated_embed, lm=create_lm(cfg)
        ) as rt:
            assert isinstance(rt, YawRuntime)
            assert await wait_ready_async(rt, timeout=20.0) is True
            idx0 = get_retrieval_index(rt)
            gen0 = rt.index_generation
            assert idx0.size >= 7 and gen0 >= 1

            hits = (await arecall_payload(rt, "orbital booster", top_k=2))["results"]
            paths = [h["source"]["rel_posix_path"] for h in hits]
            assert len(hits) == 2
            assert {"multi.json", "booster_backup.md"} == set(paths)
            assert len({(h["source"]["rel_posix_path"], h["source"]["start_line"]) for h in hits}) == 2
            assert rt.index_generation == gen0

            long_query = "orbital booster " * 80
            assert len(long_query.encode("utf-8")) > 1024
            assert len((await arecall_payload(rt, long_query, top_k=2))["results"]) == 2
            assert rt.index_generation == gen0

            # Idle / empty / ignored files must NOT rebuild RetrievalIndex
            (corpus_root / "empty.md").write_text("  \n", encoding="utf-8")
            (corpus_root / "ignored.bin").write_bytes(b"\x01\x02")
            await asyncio.sleep(0.4)
            assert rt.index_generation == gen0

            # Sequential post-READY create -> edit -> delete advance index_generation +1 each
            live_file = corpus_root / "live_new.md"
            live_file.write_text(
                "# XylophoneZither Bio\nNeil Armstrong played XylophoneZither in Ohio.\n", encoding="utf-8"
            )
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if rt.index_generation > gen0:
                    break
                await asyncio.sleep(0.05)
            assert rt.index_generation == gen0 + 1
            res = (await arecall_payload(rt, "XylophoneZither", top_k=3))["results"]
            assert any(h["source"]["rel_posix_path"] == "live_new.md" for h in res)
            assert get_status(rt).num_chunks > idx0.size
            assert get_retrieval_index(rt).size == get_status(rt).num_chunks

            gen1 = rt.index_generation
            live_file.write_text("# XylophoneZither Bio\nNeil Armstrong mastered XylophoneZither.\n", encoding="utf-8")
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and rt.index_generation == gen1:
                await asyncio.sleep(0.05)
            assert rt.index_generation == gen1 + 1

            gen2 = rt.index_generation
            live_file.unlink()
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and rt.index_generation == gen2:
                await asyncio.sleep(0.05)
            assert rt.index_generation == gen2 + 1

            # Pause inside embed_fn -> verify index_lock is NOT held and snapshot_status returns immediately
            gate_enabled.set()
            task = asyncio.create_task(arecall_payload(rt, "gateprobe", top_k=2))
            try:
                assert await asyncio.to_thread(entered_embed.wait, 5.0)
                acquired = rt.index_lock.acquire(blocking=False)
                assert acquired is True
                rt.index_lock.release()
                st = snapshot_status(rt)
                assert st.queue_depth == 1
                assert st.active_op == "recall"
            finally:
                release_embed.set()
                _ = await task

    try:
        asyncio.run(_run())
    finally:
        release_embed.set()

    leaked = [
        t.name
        for t in threading.enumerate()
        if t.ident not in threads_before and (not t.daemon or t.name.startswith("yaw-"))
    ]
    assert leaked == []


def test_bounded_semaphore_busy_program_load_redaction_and_control_token(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, queue_maxsize=2, api_key="super-secret-xyz987")
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.lock_path is not None
    assert cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc.md").write_text(
        "# Xylophone Fact\nNeil Armstrong played the XylophoneZither in Ohio.\n",
        encoding="utf-8",
    )

    two_inside = threading.Event()
    release_all = threading.Event()
    hold_enabled = threading.Event()
    in_embed = 0
    in_lock = threading.Lock()

    def slow_embed(texts: list[str]) -> NDArray[np.float32]:
        nonlocal in_embed
        if hold_enabled.is_set() and any("saturate" in t for t in texts):
            with in_lock:
                in_embed += 1
                if in_embed == 2:
                    two_inside.set()
            assert release_all.wait(timeout=5.0)
            with in_lock:
                in_embed -= 1
        return topic_embed(texts)

    def chat_responder(_turn_idx: int, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return (
            200,
            tool_reply("Submit", [{"name": "submit", "args": {"answer": "XylophoneZither"}}]),
        )

    srv, state = start_wire_replay_server(chat_responder=chat_responder)
    seen_reqs: list[dict[str, Any]] = state["chat_requests"]
    with contextlib.ExitStack() as stack:
        stack.callback(srv.server_close)
        stack.callback(srv.shutdown)
        lm = dspy.LM(
            model="openai/gemma-4-e4b",
            model_type="chat",
            api_base=state["base_url"],
            api_key="test",
            temperature=1.0,
            cache=False,
            num_retries=0,
        )

        async def _verify_runtime() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=slow_embed, lm=lm) as rt:
                # Saturate queue_maxsize=2 -> 3rd concurrent recall/read fail with BUSY
                hold_enabled.set()
                t1 = asyncio.create_task(arecall_payload(rt, "saturate one", top_k=1))
                t2 = asyncio.create_task(arecall_payload(rt, "saturate two", top_k=1))
                try:
                    assert await asyncio.to_thread(two_inside.wait, 5.0)
                    with pytest.raises(YawRuntimeError) as exc_busy_rec:
                        await arecall_payload(rt, "third caller")
                    assert exc_busy_rec.value.code == "BUSY"

                    cid = int(get_retrieval_index(rt).chunk_ids[0])
                    with pytest.raises(YawRuntimeError) as exc_busy_read:
                        await aread_chunk_payload(rt, cid)
                    assert exc_busy_read.value.code == "BUSY"
                finally:
                    release_all.set()
                    _ = await t1, t2
                hold_enabled.clear()

                # Verify default queue_maxsize == 32 and program loading precedence
                assert YawConfig(workspace_root=tmp_path).queue_maxsize == 32
                with pytest.raises(YawRuntimeError) as exc_req:
                    require_path(None, "db_path")
                assert exc_req.value.code == "INVALID_INPUT"
                assert cfg.db_path is not None and require_path(cfg.db_path, "db_path") == cfg.db_path.resolve()
                assert resolve_program_path(cfg) is None

                slip_payload = await arecall_payload(rt, "Which valve controls booster separation?", top_k=1)
                assert len(slip_payload["results"]) == 1
                ser = slip_payload["results"][0]
                assert ser["rank"] == 1
                assert ser["chunk_id"] >= 1
                assert ser["content_hash"].startswith("sha256:")
                assert "stale" not in ser and "stale_on_disk" not in ser
                assert json.loads(dump_recall_json(slip_payload)) == slip_payload
                assert f"[chunk_id={ser['chunk_id']}]" in format_recall_text(slip_payload)

                def _dummy_tool(query: str) -> str:
                    return query

                opt_agent = build_qa_agent([_dummy_tool], max_iters=cfg.react_max_iters)
                assert opt_agent.react.signature is not None
                opt_agent.react.signature = opt_agent.react.signature.with_instructions("CUSTOM_OPT_INSTR_MARKER")
                for implicit_name in ("qa_program.json", "optimize_program.json"):
                    opt_prog_path = cfg.workspace_root / ".yaw" / implicit_name
                    opt_agent.save(str(opt_prog_path), save_program=False)
                    assert resolve_program_path(cfg) is None

                alt_dir = cfg.workspace_root / "custom_rt"
                alt_dir.mkdir()
                alt_prog = alt_dir / "qa_program.json"
                opt_agent.save(str(alt_prog), save_program=False)
                alt_cfg = replace(cfg, compiled_program_path=None, db_path=alt_dir / "yaw.db")
                assert resolve_program_path(alt_cfg) is None

                qa_res_no_fallback = await aask_runtime(rt, "What instrument?")
                assert qa_res_no_fallback.answer == "XylophoneZither"
                assert "CUSTOM_OPT_INSTR_MARKER" not in json.dumps(seen_reqs[-1]["messages"])

                assert cfg.compiled_program_path is not None
                comp_agent = build_qa_agent([_dummy_tool], max_iters=cfg.react_max_iters)
                assert comp_agent.react.signature is not None
                comp_agent.react.signature = comp_agent.react.signature.with_instructions("CUSTOM_COMPILED_MARKER")
                comp_agent.save(str(cfg.compiled_program_path), save_program=False)
                assert resolve_program_path(cfg) == cfg.compiled_program_path

                qa_res_comp = await aask_runtime(rt, "What instrument?")
                assert qa_res_comp.answer == "XylophoneZither"
                assert "CUSTOM_COMPILED_MARKER" in json.dumps(seen_reqs[-1]["messages"])

                # Secret redaction (including raw auth_token without Bearer prefix) in get_status and status.json
                cfg_with_tok = replace(cfg, auth_token="raw_auth_tok_secret_789")
                rt.config = cfg_with_tok
                raw_leak = (
                    f"key={cfg.api_key} auth=Bearer tok_abc123 raw=raw_auth_tok_secret_789 "
                    "oai=sk-live987654321 url=http://user:secretpass@127.0.0.1:8888/v1"
                )
                assert "super-secret-xyz987" not in redact_secrets(raw_leak, cfg.api_key, cfg_with_tok.auth_token)
                rt.last_error = raw_leak
                redacted_st = get_status(rt)
                assert cfg.status_path is not None
                disk_text = cfg.status_path.read_text(encoding="utf-8")
                for leaked in (
                    "super-secret-xyz987",
                    "tok_abc123",
                    "raw_auth_tok_secret_789",
                    "sk-live987654321",
                    "secretpass",
                ):
                    assert redacted_st.last_error is not None and leaked not in redacted_st.last_error
                    assert leaked not in disk_text
                rt.config = cfg

                # Verify headroom clamp calculation (Python >=3.12)
                expected_cap = max(1, min(32, min(32, rt_state._available_cpu_count() + 4) - 4))
                assert sync_embed_concurrency_limit(32) == expected_cap

        try:
            asyncio.run(_verify_runtime())
        finally:
            release_all.set()

    ctrl_cfg = _cfg(tmp_path / "ctrl_lock")
    assert ctrl_cfg.corpus_root is not None and ctrl_cfg.lock_path is not None
    ctrl_cfg.corpus_root.mkdir(parents=True)
    tok_path = control_token_path(ctrl_cfg)
    with acquire_daemon_control(ctrl_cfg) as (held_lock, token):
        assert len(token) == 64
        assert tok_path.is_file() and tok_path.read_text(encoding="ascii") == token
        if os.name != "nt":
            assert stat.S_IMODE(tok_path.stat().st_mode) == 0o600
        with pytest.raises(YawRuntimeError) as exc_dup, acquire_daemon_control(ctrl_cfg):
            pass
        assert exc_dup.value.code == "BUSY"
        assert tok_path.read_text(encoding="ascii") == token

        async def _verify_owned_lock() -> None:
            async with runtime_lifespan(
                ctrl_cfg,
                live=False,
                wait_for_ready=True,
                embed_fn=slow_embed,
                lm=create_lm(ctrl_cfg),
                file_lock=held_lock,
            ) as rt_owned:
                assert rt_owned.owns_file_lock is False

        asyncio.run(_verify_owned_lock())
        assert held_lock.is_locked is True
        assert tok_path.is_file()
    assert not tok_path.exists()
    probe = filelock.FileLock(str(ctrl_cfg.lock_path), timeout=0)
    probe.acquire(timeout=0)
    probe.release()


def test_live_initial_failure_records_error_lifecycle_and_redacted_status(tmp_path: Path) -> None:
    secret_tok = "tok-initial-live-secret999"
    cfg = _cfg(tmp_path, api_key=secret_tok)
    assert cfg.corpus_root is not None and cfg.status_path is not None
    status_path = cfg.status_path
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "boom.md").write_text("# Boom\nTrigger initial live embed failure.\n", encoding="utf-8")

    def failing_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("Trigger initial live" in t for t in texts):
            raise RuntimeError(f"embed backend failed with key={secret_tok}")
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=False, embed_fn=failing_embed, lm=create_lm(cfg)
        ) as rt:
            assert rt.ready_evt is not None
            await asyncio.wait_for(rt.ready_evt.wait(), timeout=10.0)
            assert rt.lifecycle == "error"
            st = get_status(rt)
            assert st.lifecycle == "error"
            assert st.sync_state == "error"
            assert st.provider_ready is False
            assert st.last_error is not None
            assert "RuntimeError" in st.last_error
            assert secret_tok not in st.last_error
            assert rt.last_error is not None and secret_tok not in rt.last_error
            assert "[REDACTED]" in rt.last_error
            rt.last_error = "custom recorded redacted message"
            _ = snapshot_status(rt)
            assert rt.last_error == "custom recorded redacted message"
            rt.last_error = None
            synced_st = snapshot_status(rt)
            assert synced_st.last_error is not None and secret_tok not in synced_st.last_error
            assert rt.last_error is not None and secret_tok not in rt.last_error
            assert "[REDACTED]" in rt.last_error
            disk_text = status_path.read_text(encoding="utf-8")
            assert '"lifecycle": "error"' in disk_text
            assert secret_tok not in disk_text
            with pytest.raises(YawRuntimeError) as exc_nr:
                await arecall_payload(rt, "anything")
            assert exc_nr.value.code == "NOT_READY"

    asyncio.run(_run())


def test_live_initial_base_exception_transitions_to_error_and_redacts_status(tmp_path: Path) -> None:
    class _SimulatedRustPanic(BaseException):
        pass

    secret_tok = "tok-initial-panic-secret888"
    cfg = _cfg(tmp_path, api_key=secret_tok)
    assert cfg.corpus_root is not None and cfg.status_path is not None
    status_path = cfg.status_path
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "panic.md").write_text("# Panic\nTrigger initial live non-Exception panic.\n", encoding="utf-8")

    def panicking_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("Trigger initial live non-Exception panic" in t for t in texts):
            raise _SimulatedRustPanic(f"rust panic with key={secret_tok}")
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=False, embed_fn=panicking_embed, lm=create_lm(cfg)
        ) as rt:
            assert rt.ready_evt is not None
            await asyncio.wait_for(rt.ready_evt.wait(), timeout=10.0)
            assert rt.lifecycle == "error"
            assert isinstance(rt.pipeline.error, RuntimeError)
            assert isinstance(rt.pipeline.error.__cause__, BaseException)
            st = get_status(rt)
            assert st.lifecycle == "error"
            assert st.sync_state == "error"
            assert st.provider_ready is False
            assert st.last_error is not None
            assert "RuntimeError" in st.last_error
            assert "_SimulatedRustPanic" in st.last_error
            assert secret_tok not in st.last_error
            assert rt.last_error is not None and secret_tok not in rt.last_error
            disk_text = status_path.read_text(encoding="utf-8")
            assert '"lifecycle": "error"' in disk_text
            assert secret_tok not in disk_text
            with pytest.raises(YawRuntimeError) as exc_nr:
                await arecall_payload(rt, "anything")
            assert exc_nr.value.code == "NOT_READY"

    asyncio.run(_run())


def test_live_initial_http_500_transitions_to_error_and_redacts_status(tmp_path: Path) -> None:
    secret_tok = "tok-initial-http500-secret555"

    class _FailingEmbedHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = json.dumps({"error": {"message": f"upstream 500 for key={secret_tok}"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FailingEmbedHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        cfg = replace(_cfg(tmp_path, api_key=secret_tok), base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        assert cfg.corpus_root is not None and cfg.status_path is not None
        status_path = cfg.status_path
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "http500.md").write_text(
            "# HTTP 500\nTrigger real DSPy HTTP 500 embedding failure.\n",
            encoding="utf-8",
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=False, embed_fn=None, lm=create_lm(cfg)) as rt:
                assert rt.ready_evt is not None
                await asyncio.wait_for(rt.ready_evt.wait(), timeout=15.0)
                assert rt.lifecycle == "error"
                assert isinstance(rt.pipeline.error, RuntimeError)
                assert rt.pipeline.error.__cause__ is not None
                assert type(rt.pipeline.error.__cause__).__name__ == "InternalServerError"
                st = get_status(rt)
                assert st.lifecycle == "error"
                assert st.sync_state == "error"
                assert st.provider_ready is False
                assert st.last_error is not None
                assert "RuntimeError" in st.last_error
                assert "InternalServerError" in st.last_error
                assert secret_tok not in st.last_error
                assert rt.last_error is not None and secret_tok not in rt.last_error
                disk_text = status_path.read_text(encoding="utf-8")
                assert '"lifecycle": "error"' in disk_text
                assert secret_tok not in disk_text
                with pytest.raises(YawRuntimeError) as exc_nr:
                    await arecall_payload(rt, "anything")
                assert exc_nr.value.code == "NOT_READY"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()

        srv_thread.join(timeout=5.0)


def test_live_post_ready_index_not_ready_fallback_and_consistency_guard(tmp_path: Path) -> None:
    def rank_embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts)

    def _chat_qa(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply(
                "Search", [{"name": "search_passages", "args": {"query": "QuasarPulse99", "top_k": 1}}]
            )
        import re as _re

        cids = _re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Found [chunk_id={cids[0]}]"}}])

    srv, state = start_wire_replay_server(chat_responder=_chat_qa)
    try:
        cfg = make_test_config(
            tmp_path,
            base_url=state["base_url"],
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        assert cfg.corpus_root is not None and cfg.db_path is not None
        db_path = cfg.db_path
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "doc_lex.md").write_text(
            "# Lexical Target\nQuasarPulse99 appears in lexical target doc_lex.\n",
            encoding="utf-8",
        )
        (cfg.corpus_root / "doc_dense.md").write_text(
            "# Dense Target\nOrbital telemetry station report alpha beta gamma.\n",
            encoding="utf-8",
        )

        with pytest.raises(YawRuntimeError) as exc_empty, contextlib.closing(open_readonly_db(db_path)):
            pass
        assert exc_empty.value.code == "INDEX_NOT_READY"

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=rank_embed, lm=create_lm(cfg)
            ) as rt:
                idx0 = get_retrieval_index(rt)
                gen0 = rt.index_generation
                assert idx0.size >= 2 and gen0 >= 1

                rec_payload = await arecall_payload(rt, "QuasarPulse99", top_k=1)
                assert rec_payload["results"][0]["source"]["rel_posix_path"] == "doc_lex.md"
                assert isinstance(rec_payload["log_bf"], float) and isinstance(rec_payload["coverage"], float)
                assert "certainty: log_bf=" in format_recall_text(rec_payload)
                qa_res = await aask_runtime(rt, "Which doc matches QuasarPulse99?")
                assert qa_res.passages[0].pointer.rel_posix_path == "doc_lex.md"

                with contextlib.closing(open_readonly_db(db_path)) as ro_conn:
                    _ = build_retrieval_index(
                        ro_conn,
                        expected_embedding_model=cfg.embedding_model,
                        expected_task_mode=cfg.embedding_task_mode,
                    )
                    with pytest.raises(YawRuntimeError) as exc_mm:
                        build_retrieval_index(
                            ro_conn,
                            expected_embedding_model="mismatched-model",
                            expected_task_mode=cfg.embedding_task_mode,
                        )
                    assert exc_mm.value.code == "INDEX_NOT_READY"

                # 1. Transient post-ready INDEX_NOT_READY falls back to prior idx0 without advancing index_generation
                with contextlib.closing(sqlite3.connect(db_path)) as rw_conn:
                    orig_vsha = str(rw_conn.execute("SELECT vec_sha256 FROM rabitq_index WHERE id = 1").fetchone()[0])
                    rw_conn.execute("UPDATE rabitq_index SET vec_sha256 = 'transient_stale_sha' WHERE id = 1")
                    rw_conn.commit()
                fallback_idx = reload_retrieval_index(rt)
                assert fallback_idx is idx0
                assert rt.index_generation == gen0

                # 2. Restore fingerprint and introduce CONSISTENCY_ERROR -> NEVER swallowed by reload_retrieval_index
                with contextlib.closing(sqlite3.connect(db_path)) as rw_conn:
                    rw_conn.execute(
                        "UPDATE rabitq_index SET vec_sha256 = ?, codes_blob = X'0001' WHERE id = 1",
                        (orig_vsha,),
                    )
                    rw_conn.commit()
                with pytest.raises(YawRuntimeError) as exc_cons:
                    reload_retrieval_index(rt)
                assert exc_cons.value.code == "CONSISTENCY_ERROR"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_post_ready_pipeline_failure_transitions_to_error_and_blocks_queries(tmp_path: Path) -> None:
    secret_tok = "tok-post-ready-secret777"
    cfg = _cfg(tmp_path, api_key=secret_tok)
    assert cfg.corpus_root is not None and cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "apollo.md").write_text(
        "# Apollo 11\nNeil Armstrong commanded Apollo 11 to the Moon.\n",
        encoding="utf-8",
    )

    def post_ready_failing_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("POST_READY_EMBED_BOOM" in t for t in texts):
            raise RuntimeError(f"post-ready embed boom key={secret_tok}")
        return topic_embed(texts)

    srv, state = start_wire_replay_server(chat_responder=lambda _t, _p: (200, "Insufficient references in corpus"))
    cfg = replace(cfg, base_url=state["base_url"], api_key=secret_tok)
    assert cfg.corpus_root is not None and cfg.status_path is not None
    corpus_root, status_path = cfg.corpus_root, cfg.status_path

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=True, embed_fn=post_ready_failing_embed, lm=create_lm(cfg)
        ) as rt:
            assert get_status(rt).lifecycle == "ready"
            assert get_status(rt).provider_ready is True
            assert (await arecall_payload(rt, "Apollo", top_k=1))["results"]

            (corpus_root / "boom_after.md").write_text(
                "# Trigger\nPOST_READY_EMBED_BOOM breaks live ingestion.\n",
                encoding="utf-8",
            )
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and rt.pipeline.error is None:
                await asyncio.sleep(0.05)
            assert rt.pipeline.error is not None

            with pytest.raises(YawRuntimeError) as exc_rec:
                await arecall_payload(rt, "Apollo")
            assert exc_rec.value.code == "NOT_READY"

            st = get_status(rt)
            assert st.lifecycle == "error"
            assert st.provider_ready is False
            assert st.sync_state == "error"
            assert st.last_error is not None
            assert "RuntimeError" in st.last_error
            assert secret_tok not in st.last_error
            assert rt.last_error is not None and secret_tok not in rt.last_error
            assert "[REDACTED]" in rt.last_error
            rt.last_error = "custom recorded redacted message"
            _ = snapshot_status(rt)
            assert rt.last_error == "custom recorded redacted message"
            rt.last_error = None
            synced_st = snapshot_status(rt)
            assert synced_st.last_error is not None and secret_tok not in synced_st.last_error
            assert rt.last_error is not None and secret_tok not in rt.last_error
            assert "[REDACTED]" in rt.last_error
            disk_text = status_path.read_text(encoding="utf-8")
            assert '"lifecycle": "error"' in disk_text
            assert secret_tok not in disk_text

    try:
        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_arecall_awaits_dspy_batch_embedder_acall_under_l3_semaphores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "doc.md").write_text("# Doc\nOrbital booster valve note.\n", encoding="utf-8")

        aclose_calls = 0

        async def _run() -> None:
            nonlocal aclose_calls
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=create_lm(cfg)) as rt:
                assert isinstance(rt.embed_fn, DspyBatchEmbedder)
                assert rt.embed_uses_async is True
                acall_calls: list[list[str]] = []
                orig_acall = rt.embed_fn.acall
                orig_aclose = rt.embed_fn.aclose

                async def _spy_acall(texts: list[str]) -> NDArray[np.float32]:
                    acall_calls.append(list(texts))
                    return await orig_acall(texts)

                async def _spy_aclose() -> None:
                    nonlocal aclose_calls
                    aclose_calls += 1
                    await orig_aclose()

                monkeypatch.setattr(rt.embed_fn, "acall", _spy_acall)
                monkeypatch.setattr(rt.embed_fn, "aclose", _spy_aclose)
                monkeypatch.setattr(
                    rt.embed_fn,
                    "__call__",
                    lambda _texts: pytest.fail("arecall_payload must not call sync __call__ on DspyBatchEmbedder"),
                )
                first_payload = await arecall_payload(rt, "orbital booster", top_k=1)
                assert len(first_payload["results"]) == 1
                payload = await arecall_payload(rt, "orbital booster", top_k=1)
                assert len(payload["results"]) == 1
                assert isinstance(payload["log_bf"], float) and isinstance(payload["coverage"], float)
                assert "certainty: log_bf=" in format_recall_text(payload)
                assert json.loads(dump_recall_json(payload)) == payload
                assert len(acall_calls) == 2

        asyncio.run(_run())
        assert aclose_calls >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_async_arecall_keff_uses_acall_never_sync_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path / "keff_async"), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        for k in range(4):
            (cfg.corpus_root / f"stage_{k}.md").write_text(
                f"# Booster Stage {k}\n\n"
                f"Background telemetry overview for stage {k}.\n\n"
                f"Orbital booster valve specification record {k}.\n",
                encoding="utf-8",
            )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=create_lm(cfg)) as rt:
                assert isinstance(rt.embed_fn, DspyBatchEmbedder)
                acall_calls: list[list[str]] = []
                orig_acall = rt.embed_fn.acall

                async def _spy_acall(texts: list[str]) -> NDArray[np.float32]:
                    acall_calls.append(list(texts))
                    return await orig_acall(texts)

                monkeypatch.setattr(rt.embed_fn, "acall", _spy_acall)
                monkeypatch.setattr(
                    rt.embed_fn,
                    "__call__",
                    lambda _texts: pytest.fail("arecall_payload Keff must not call sync __call__ on DspyBatchEmbedder"),
                )
                payload = await arecall_payload(rt, "orbital booster valve specification", top_k=3)
                assert len(payload["results"]) == 3
                assert len(acall_calls) == 2
                assert len(acall_calls[0]) == 1
                assert len(acall_calls[1]) >= 2

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_tier0_zero_slm_mode_and_wiki_apis(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Booster\nOrbital booster valve calibration baseline.\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            assert rt.lm is None and rt.scout_queue is None
            res = await arecall_payload(rt, "orbital booster", top_k=2)
            assert len(res["results"]) >= 1 and "card_queued" not in res
            cid = int(res["results"][0]["chunk_id"])

            written = await write_wiki_and_sync(
                rt,
                slug="t0-note",
                title="Tier Zero Note",
                body="Synthesized orbital booster baseline citing [[alpha.md]].",
                source_chunk_ids=[cid],
            )
            assert written["changed"] is True and written["synced"] is True
            assert len(list_wiki_entries(rt)) == 1
            assert "Tier Zero Note" in read_wiki_entry(rt, "t0-note")
            assert (await aread_chunk_payload(rt, cid))["results"][0]["chunk_id"] == cid
            assert isinstance((await aexpand_neighbors_payload(rt, cid, top_k=4))["results"], list)
            assert lint_wiki(cfg).ok is True
            with pytest.raises(YawRuntimeError) as exc_once:
                await aask_runtime(rt, "Who?")
            assert exc_once.value.code == "MODEL_ERROR"

    asyncio.run(_run())


def test_write_wiki_and_sync_reactive_event_persistence_and_stale_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    alpha_path = cfg.corpus_root / "alpha.md"
    alpha_path.write_text("# Apollo 11\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            apollo_hits = await arecall_payload(rt, "Apollo 11", top_k=2)
            alpha_cid = int(apollo_hits["results"][0]["chunk_id"])

            sleep_calls: list[float] = []

            async def _no_poll_sleep(delay: float) -> None:
                sleep_calls.append(delay)
                raise AssertionError(f"write_wiki_and_sync must await Event reactively, not sleep({delay})")

            with monkeypatch.context() as mp:
                mp.setattr(asyncio, "sleep", _no_poll_sleep)
                res = await write_wiki_and_sync(
                    rt,
                    slug="reactive-card",
                    title="Reactive Card",
                    body="Reactive wiki card indexed without polling.",
                    source_chunk_ids=[alpha_cid],
                    wait_for_sync=True,
                )
            assert sleep_calls == []
            assert res["changed"] is True and res["synced"] is True and res["card_queued"] is False
            assert "wiki:reactive-card.md" in get_retrieval_index(rt).doc_titles

            queued = await write_wiki_and_sync(
                rt,
                slug="async-card",
                title="Async Card",
                body="Queued card body.",
                wait_for_sync=False,
            )
            assert queued["changed"] is True and queued["synced"] is False and queued["card_queued"] is True

            alpha_path.write_text("# Apollo 11\nModified disk text after indexing.\n", encoding="utf-8")
            with pytest.raises(YawRuntimeError) as exc_stale:
                await write_wiki_and_sync(
                    rt,
                    slug="stale-src",
                    title="Stale Source",
                    body="Should reject stale disk file.",
                    source_chunk_ids=[alpha_cid],
                )
            assert exc_stale.value.code == "CONSISTENCY_ERROR"

    asyncio.run(_run())

    async def _verify_restart() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt_restart:
            assert "wiki:reactive-card.md" in get_retrieval_index(rt_restart).doc_titles

    asyncio.run(_verify_restart())


def test_background_scout_queue_with_and_without_slm(tmp_path: Path) -> None:
    chat_gate = threading.Event()

    def _scout_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chat_gate.wait(timeout=10.0)
        cids = list(
            dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", json.dumps(req.get("messages", []))))
        )
        assert len(cids) >= 2, "Expected >=2 [chunk_id=<int>] in scout prompt"
        fields = {
            "slug": "scout-bridge",
            "pref_label": "Scout Bridge",
            "alt_labels": "apollo telemetry, booster bridge",
            "related_titles": "Apollo Note 0",
            "kind": "concept",
            "body": f"Grounded Apollo telemetry synthesis note [chunk_id={cids[0]}] [chunk_id={cids[1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_scout_chat)
    try:
        cfg_slm = replace(
            _cfg(tmp_path / "with_slm"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "with_slm" / "wiki",
        )
        assert cfg_slm.corpus_root is not None and cfg_slm.wiki_root is not None
        cfg_slm.corpus_root.mkdir(parents=True)
        cfg_slm.wiki_root.mkdir(parents=True)
        for idx in range(4):
            (cfg_slm.corpus_root / f"doc_{idx}.md").write_text(
                f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
                encoding="utf-8",
            )

        async def _run_slm() -> None:
            async with runtime_lifespan(
                cfg_slm, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg_slm)
            ) as rt:
                assert rt.scout_queue is not None
                t0 = time.monotonic()
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert time.monotonic() - t0 < 2.0
                assert payload["card_queued"] is True

                wait_evt = asyncio.Event()
                rt.reconcile_waiters.add(wait_evt)
                try:
                    chat_gate.set()
                    deadline = time.monotonic() + 15.0
                    while "wiki:scout-bridge.md" not in get_retrieval_index(rt).doc_titles:
                        remaining = deadline - time.monotonic()
                        assert remaining > 0, "Background scout card was not indexed in time"
                        wait_evt.clear()
                        await asyncio.wait_for(wait_evt.wait(), timeout=remaining)
                finally:
                    rt.reconcile_waiters.discard(wait_evt)
                assert any(e["slug"] == "scout-bridge" for e in list_wiki_entries(rt))

        asyncio.run(_run_slm())
        assert state["chat"] >= 1

        chat_before_no_slm = int(state["chat"])
        cfg_no_slm = replace(
            _cfg(tmp_path / "no_slm"),
            base_url=state["base_url"],
            qa_model="",
            wiki_root=tmp_path / "no_slm" / "wiki",
        )
        assert cfg_no_slm.corpus_root is not None and cfg_no_slm.wiki_root is not None
        cfg_no_slm.corpus_root.mkdir(parents=True)
        cfg_no_slm.wiki_root.mkdir(parents=True)
        for idx in range(4):
            (cfg_no_slm.corpus_root / f"doc_{idx}.md").write_text(
                f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
                encoding="utf-8",
            )

        async def _run_no_slm() -> None:
            async with runtime_lifespan(
                cfg_no_slm, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=None
            ) as rt:
                assert rt.lm is None and rt.scout_queue is None
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert "card_queued" not in payload

        asyncio.run(_run_no_slm())
        assert state["chat"] == chat_before_no_slm
    finally:
        chat_gate.set()
        srv.shutdown()
        srv.server_close()


def test_scout_stale_filtering_mixed_sources_and_lm_sem_serialization(tmp_path: Path) -> None:
    hold_reingest = threading.Event()
    hold_reingest.set()

    def guarded_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("STALE_DISK_EDIT" in t for t in texts):
            hold_reingest.wait(timeout=10.0)
        return topic_embed(
            texts,
            dim=64,
            topics=(DEFAULT_TOPICS[0], DEFAULT_TOPICS[2], DEFAULT_TOPICS[1]),
            noise_scale=0.005,
        )

    def _mixed_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cids = list(
            dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", json.dumps(req.get("messages", []))))
        )
        assert len(cids) >= 2, "Expected >=2 fresh [chunk_id=<int>] in scout prompt"
        fields = {
            "slug": "mixed-scout-card",
            "pref_label": "Mixed Scout Card",
            "alt_labels": "shared rover telemetry, fresh apollo",
            "related_titles": "Fresh",
            "kind": "concept",
            "body": f"Synthesized strictly from fresh sources [chunk_id={cids[0]}] [chunk_id={cids[-1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_mixed_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "mixed_scout"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "mixed_scout" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        stale_file = cfg.corpus_root / "doc_stale.md"
        fresh_file = cfg.corpus_root / "doc_fresh.md"
        stale_file.write_text(
            "# Stale\nQuasarStaleOnly QuasarStaleOnly orbital booster valve specification.\n", encoding="utf-8"
        )
        fresh_file.write_text(
            "# Fresh\nSharedRoverTelemetry SharedRoverTelemetry apollo lunar moon commander.\n", encoding="utf-8"
        )
        for idx in range(6):
            (cfg.corpus_root / f"extra_{idx}.md").write_text(
                f"# Extra {idx}\nApollo lunar orbital booster valve archive record {idx}.\n",
                encoding="utf-8",
            )

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=guarded_embed, lm=create_lm(cfg)
            ) as rt:
                # 1. Corrupt stale_file on disk while holding live re-ingest; all-stale recall must NOT queue scout.
                hold_reingest.clear()
                stale_file.write_text("# Stale\nSTALE_DISK_EDIT breaks fingerprint match.\n", encoding="utf-8")
                all_stale_payload = await arecall_payload(rt, "QuasarStaleOnly", top_k=1)
                assert all_stale_payload["results"][0]["source"]["rel_posix_path"] == "doc_stale.md"
                assert all_stale_payload["results"][0].get("stale") is True
                assert "card_queued" not in all_stale_payload
                await asyncio.sleep(0.15)
                assert state["chat"] == 0

                # 2. Mixed fresh+stale passages: hold async_lm_sem to verify scout serializes on lm_sem,
                #    then verify persisted card cites ONLY fresh_file.
                _, _, lm_sem = rt_state.ensure_async_primitives(rt)
                await lm_sem.acquire()
                try:
                    mixed_payload = await arecall_payload(
                        rt, "QuasarStaleOnly SharedRoverTelemetry orbital apollo", top_k=2
                    )
                    rels = {r["source"]["rel_posix_path"]: r.get("stale", False) for r in mixed_payload["results"]}
                    assert rels == {"doc_stale.md": True, "doc_fresh.md": False}
                    assert mixed_payload["card_queued"] is True
                    await asyncio.sleep(0.15)
                    assert state["chat"] == 0
                finally:
                    lm_sem.release()

                wait_evt = asyncio.Event()
                rt.reconcile_waiters.add(wait_evt)
                try:
                    deadline = time.monotonic() + 15.0
                    while "wiki:mixed-scout-card.md" not in get_retrieval_index(rt).doc_titles:
                        remaining = deadline - time.monotonic()
                        assert remaining > 0, "Mixed-source scout card was not indexed in time"
                        wait_evt.clear()
                        await asyncio.wait_for(wait_evt.wait(), timeout=remaining)
                finally:
                    rt.reconcile_waiters.discard(wait_evt)

                assert state["chat"] >= 1
                entries = {e["slug"]: e for e in list_wiki_entries(rt)}
                assert "mixed-scout-card" in entries
                src_paths = [s["rel_path"] for s in entries["mixed-scout-card"]["sources"]]
                assert "doc_fresh.md" in src_paths and "doc_stale.md" not in src_paths

        asyncio.run(_run())
    finally:
        hold_reingest.set()
        srv.shutdown()
        srv.server_close()


async def _assert_invalid_id_and_wiki_inputs(rt: YawRuntime) -> None:
    bad_ids: tuple[Any, ...] = (0, -1, True, False, "1", 1.5)
    for bad_id in bad_ids:
        with pytest.raises(YawRuntimeError) as exc_exp:
            await aexpand_neighbors_payload(rt, bad_id)
        assert exc_exp.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_read:
            await aread_chunk_payload(rt, bad_id)
        assert exc_read.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_wiki:
            await write_wiki_and_sync(
                rt,
                slug="card",
                title="Card",
                body="Body",
                source_chunk_ids=[bad_id],
            )
        assert exc_wiki.value.code == "INVALID_INPUT"

    with pytest.raises(YawRuntimeError) as exc_slug:
        read_wiki_entry(rt, "../escape")
    assert exc_slug.value.code == "INVALID_INPUT"


def test_positive_chunk_id_and_wiki_validation_precedence(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            rt.lifecycle = "starting"
            await _assert_invalid_id_and_wiki_inputs(rt)
            with pytest.raises(YawRuntimeError) as exc_nr_exp:
                await aexpand_neighbors_payload(rt, 1)
            assert exc_nr_exp.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_read:
                await aread_chunk_payload(rt, 1)
            assert exc_nr_read.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_wiki:
                await write_wiki_and_sync(rt, slug="card", title="Card", body="Body", source_chunk_ids=[1])
            assert exc_nr_wiki.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_rwiki:
                read_wiki_entry(rt, "card")
            assert exc_nr_rwiki.value.code == "NOT_READY"
            rt.lifecycle = "ready"

        assert rt.lifecycle == "stopped"
        await _assert_invalid_id_and_wiki_inputs(rt)
        with pytest.raises(YawRuntimeError) as exc_sd_exp:
            await aexpand_neighbors_payload(rt, 1)
        assert exc_sd_exp.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_read:
            await aread_chunk_payload(rt, 1)
        assert exc_sd_read.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_wiki:
            await write_wiki_and_sync(rt, slug="card", title="Card", body="Body", source_chunk_ids=[1])
        assert exc_sd_wiki.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_rwiki:
            read_wiki_entry(rt, "card")
        assert exc_sd_rwiki.value.code == "SHUTTING_DOWN"

    asyncio.run(_run())


def test_scout_error_handling_propagates_failures_and_records_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from dspy.lm15 import LM15Error

    cfg = replace(
        _cfg(tmp_path / "scout_errors"),
        base_url="http://127.0.0.1:1/v1",
        wiki_root=tmp_path / "scout_errors" / "wiki",
        api_key="secret-scout-err-key",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    for idx in range(4):
        (cfg.corpus_root / f"doc_{idx}.md").write_text(
            f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
            encoding="utf-8",
        )

    lm = create_lm(cfg)
    failures: tuple[tuple[type[Exception], Exception], ...] = (
        (YawRuntimeError, YawRuntimeError("MODEL_ERROR", "transient scout failure secret-scout-err-key")),
        (DSPyError, DSPyError("malformed dspy output")),
        (LM15Error, LM15Error("lm15 failure")),
        (OSError, OSError("disk full")),
        (TimeoutError, TimeoutError("lm timeout")),
        (ValueError, ValueError("bad scout value")),
        (TypeError, TypeError("unexpected scout bug")),
    )

    runtime_logger = logging.getLogger("yaw.runtime")
    runtime_logger.addHandler(caplog.handler)
    caplog.set_level(logging.ERROR, logger="yaw.runtime")
    try:
        for exc_cls, exc_obj in failures:
            caplog.clear()

            def _raise_err(*_args: Any, _exc: Exception = exc_obj, **_kwargs: Any) -> tuple[str, str, str, str] | None:
                raise _exc

            monkeypatch.setattr(rt_scout, "synthesize_scout_card", _raise_err)

            async def _run_fail(expected_cls: type[Exception] = exc_cls) -> None:
                async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                    assert rt.scout_queue is not None
                    payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                    assert payload["card_queued"] is True
                    with pytest.raises(expected_cls):
                        await wait_for_scout_idle(rt, timeout=5.0)
                    assert rt.lifecycle == "error"
                    assert rt.last_error is not None
                    assert expected_cls.__name__ in rt.last_error
                    assert "secret-scout-err-key" not in rt.last_error

            with pytest.raises(exc_cls):
                asyncio.run(_run_fail())
            errors = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.ERROR]
            assert any(f"Fatal wiki scout worker error: {exc_cls.__name__}:" in msg for msg in errors)
    finally:
        runtime_logger.removeHandler(caplog.handler)


def test_runtime_lifespan_failure_cleanup_wait_ready_and_status_edges(tmp_path: Path) -> None:
    secret_tok = "tok-catchup-fail-secret42"
    cfg_fail = _cfg(tmp_path / "fail_catchup", api_key=secret_tok)
    assert cfg_fail.corpus_root is not None and cfg_fail.lock_path is not None and cfg_fail.status_path is not None
    cfg_fail.corpus_root.mkdir(parents=True)
    (cfg_fail.corpus_root / "doc.md").write_text("# Doc\nTrigger catchup fail.\n", encoding="utf-8")

    def boom_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("Trigger catchup" in t for t in texts):
            raise RuntimeError(f"catchup embed failure key={secret_tok}")
        return topic_embed(texts)

    async def _run_catchup_fail() -> None:
        async with runtime_lifespan(cfg_fail, live=False, wait_for_ready=True, embed_fn=boom_embed, lm=None):
            pass

    with pytest.raises(RuntimeError, match="catchup embed failure"):
        asyncio.run(_run_catchup_fail())
    probe_lock = filelock.FileLock(str(cfg_fail.lock_path), timeout=0)
    probe_lock.acquire(timeout=0)
    probe_lock.release()

    # Pipeline created before _build_runtime_instance failure -> closes pipeline & releases lock
    cfg_pre = _cfg(tmp_path / "fail_pre_rt")
    assert cfg_pre.corpus_root is not None and cfg_pre.lock_path is not None
    cfg_pre.corpus_root.mkdir(parents=True)
    object.__setattr__(cfg_pre, "queue_maxsize", -1)

    async def _run_pre_fail() -> None:
        async with runtime_lifespan(cfg_pre, live=False, wait_for_ready=False, embed_fn=topic_embed, lm=None):
            pass

    with pytest.raises(ValueError):
        asyncio.run(_run_pre_fail())
    probe_pre = filelock.FileLock(str(cfg_pre.lock_path), timeout=0)
    probe_pre.acquire(timeout=0)
    probe_pre.release()

    # read_db_chunk_count & build_retrieval_index on empty sqlite DB missing 'chunks' table
    cfg_notbl = _cfg(tmp_path / "no_chunks_tbl")
    assert cfg_notbl.corpus_root is not None and cfg_notbl.db_path is not None
    cfg_notbl.corpus_root.mkdir(parents=True)
    cfg_notbl.db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(cfg_notbl.db_path)):
        pass
    assert read_db_chunk_count(cfg_notbl.db_path) == 0
    with contextlib.closing(open_readonly_db(cfg_notbl.db_path)) as empty_ro:
        assert build_retrieval_index(empty_ro).size == 0

    # runtime_lifespan ready_timeout=None waits cleanly until initial indexing is ready
    cfg_none_tmo = _cfg(tmp_path / "none_ready_tmo")
    assert cfg_none_tmo.corpus_root is not None
    cfg_none_tmo.corpus_root.mkdir(parents=True)
    (cfg_none_tmo.corpus_root / "note.md").write_text("# Note\nReady timeout None check.\n", encoding="utf-8")

    async def _run_none_tmo() -> None:
        async with runtime_lifespan(
            cfg_none_tmo, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=topic_embed, lm=None
        ) as rt_none:
            assert get_status(rt_none).lifecycle == "ready"
            assert await wait_ready_async(rt_none, timeout=None) is True

    asyncio.run(_run_none_tmo())

    # wait_ready_async on catch-up runtime, stop_event abort, _mark_ready stopping, and OSError status
    cfg_wait = _cfg(tmp_path / "wait_catchup")
    assert cfg_wait.corpus_root is not None and cfg_wait.db_path is not None
    cfg_wait.corpus_root.mkdir(parents=True)
    (cfg_wait.corpus_root / "note.md").write_text("# Note\nOrbital booster valve note.\n", encoding="utf-8")

    async def _run_wait_catchup() -> None:
        async with runtime_lifespan(
            cfg_wait, live=False, wait_for_ready=False, embed_fn=topic_embed, lm=None
        ) as rt_async:
            assert await wait_ready_async(rt_async, timeout=10.0) is True
            assert cfg_wait.db_path is not None and read_db_chunk_count(cfg_wait.db_path) >= 1
            rt_async.stop_event.set()
            assert await wait_ready_async(rt_async, timeout=1.0) is False
            rt_async.stop_event.clear()
            rt_async.lifecycle = "stopping"
            assert await wait_ready_async(rt_async, timeout=1.0) is False
            rt_async.lifecycle = "ready"

            status_dir = tmp_path / "status_is_dir"
            status_dir.mkdir(parents=True)
            object.__setattr__(rt_async.config, "status_path", status_dir)
            assert get_status(rt_async).lifecycle == "ready"

    asyncio.run(_run_wait_catchup())

    # Live runtime wait_ready_async timeout/error, and _on_error while rt=None
    cfg_live = _cfg(tmp_path / "live_wait")
    assert cfg_live.corpus_root is not None
    cfg_live.corpus_root.mkdir(parents=True)
    (cfg_live.corpus_root / "gate.md").write_text("# Gate\nLive wait probe document.\n", encoding="utf-8")

    gate_ev = threading.Event()
    fail_on_probe = threading.Event()

    def gated_live_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("Live wait probe" in t for t in texts):
            gate_ev.wait(timeout=10.0)
            if fail_on_probe.is_set():
                raise RuntimeError("live wait_ready_async boom")
        return topic_embed(texts)

    async def _run_live_wait() -> None:
        async with runtime_lifespan(
            cfg_live, live=True, wait_for_ready=False, embed_fn=gated_live_embed, lm=None
        ) as rt:
            assert await wait_ready_async(rt, timeout=0.02) is False
            fail_on_probe.set()
            gate_ev.set()
            with pytest.raises(RuntimeError, match="live wait_ready_async boom"):
                await wait_ready_async(rt, timeout=10.0)
            assert rt.config.status_path is not None
            disk_status = json.loads(rt.config.status_path.read_text(encoding="utf-8"))
            assert disk_status["lifecycle"] == "error"

        # runtime_lifespan(live=True, wait_for_ready=True) with externally fired ready_evt while starting -> NOT_READY
        cfg_nr_tmo = _cfg(tmp_path / "live_wait_tmo")
        assert cfg_nr_tmo.corpus_root is not None
        cfg_nr_tmo.corpus_root.mkdir(parents=True)
        (cfg_nr_tmo.corpus_root / "slow.md").write_text("# Slow\nTrigger wait_for_ready timeout.\n", encoding="utf-8")
        ext_ready_evt = asyncio.Event()
        loop = asyncio.get_running_loop()
        hold_slow = threading.Event()

        def hold_embed(texts: list[str]) -> NDArray[np.float32]:
            if any("Trigger wait_for_ready" in t for t in texts):
                loop.call_soon_threadsafe(ext_ready_evt.set)
                hold_slow.wait(timeout=5.0)
            return topic_embed(texts)

        try:
            with pytest.raises(YawRuntimeError) as exc_not_ready:
                async with runtime_lifespan(
                    cfg_nr_tmo,
                    live=True,
                    wait_for_ready=True,
                    embed_fn=hold_embed,
                    lm=None,
                    ready_evt=ext_ready_evt,
                ):
                    pass
            assert exc_not_ready.value.code == "NOT_READY"
        finally:
            hold_slow.set()

    try:
        asyncio.run(_run_live_wait())
    finally:
        gate_ev.set()


def test_aask_runtime_busy_wiki_edges_and_scout_worker_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chat_mode = {"ungrounded": False}

    def _ask_chat(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "orbital", "top_k": 1}}])
        if chat_mode["ungrounded"]:
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"answer": "Bad secret-qa-tok [chunk_id=999999]"}}],
            )
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": "Orbital valve verified"}}])

    srv, state = start_wire_replay_server(chat_responder=_ask_chat)
    try:
        # 1. Single-chunk corpus, no wiki_root, queue_maxsize=1: aask_runtime happy/error, grep, allow_scout=False
        cfg_no_wiki = replace(
            _cfg(tmp_path / "ask_nowiki", queue_maxsize=1, api_key="secret-qa-tok"),
            base_url=state["base_url"],
            wiki_root=None,
        )
        assert cfg_no_wiki.corpus_root is not None
        cfg_no_wiki.corpus_root.mkdir(parents=True)
        (cfg_no_wiki.corpus_root / "single.md").write_text(
            "# Single\nOrbital booster valve calibration specification.\n",
            encoding="utf-8",
        )

        async def _run_no_wiki() -> None:
            async with runtime_lifespan(
                cfg_no_wiki, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg_no_wiki)
            ) as rt:
                qa_res = await aask_runtime(rt, "What is calibrated?")
                assert qa_res.answer == "Orbital valve verified"

                # aask_runtime INVALID_INPUT & MODEL_ERROR on ungrounded answer
                with pytest.raises(YawRuntimeError) as exc_blank:
                    await aask_runtime(rt, "   ")
                assert exc_blank.value.code == "INVALID_INPUT"

                chat_mode["ungrounded"] = True
                with pytest.raises(YawRuntimeError) as exc_mod:
                    await aask_runtime(rt, "Fail QA?")
                assert exc_mod.value.code == "MODEL_ERROR"

                # alexical_grep_payload & allow_scout=False
                grep_res = await alexical_grep_payload(rt, "calibration", top_k=5)
                assert len(grep_res["results"]) == 1
                rec_no_scout = await arecall_payload(rt, "orbital", top_k=1, allow_scout=False)
                assert "card_queued" not in rec_no_scout

                # single-chunk expand_neighbors returns empty results & invalid top_k raises INVALID_INPUT
                cid = int(rec_no_scout["results"][0]["chunk_id"])
                assert await aexpand_neighbors_payload(rt, cid, top_k=4) == {"results": []}
                with pytest.raises(YawRuntimeError) as exc_tk:
                    await aexpand_neighbors_payload(rt, cid, top_k=0)
                assert exc_tk.value.code == "INVALID_INPUT"
                with pytest.raises(YawRuntimeError) as exc_tk2:
                    await aexpand_neighbors_payload(rt, cid, top_k=MAX_RECALL_TOP_K + 1)
                assert exc_tk2.value.code == "INVALID_INPUT"

                # wiki_root=None guards
                assert list_wiki_entries(rt) == []
                with pytest.raises(YawRuntimeError) as exc_rw:
                    read_wiki_entry(rt, "note")
                assert exc_rw.value.code == "INVALID_INPUT"
                with pytest.raises(YawRuntimeError) as exc_ww:
                    await write_wiki_and_sync(rt, slug="note", title="Note", body="Body")
                assert exc_ww.value.code == "INVALID_INPUT"

        asyncio.run(_run_no_wiki())

        # 2. Wiki arg validation, source dedup/unknown, _await_wiki_card_sync timeout/stop, and scout worker edges
        cfg_wiki = replace(
            _cfg(tmp_path / "wiki_edges"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "wiki_edges" / "wiki",
        )
        assert cfg_wiki.corpus_root is not None and cfg_wiki.wiki_root is not None and cfg_wiki.db_path is not None
        cfg_wiki.corpus_root.mkdir(parents=True)
        cfg_wiki.wiki_root.mkdir(parents=True)
        (cfg_wiki.corpus_root / "alpha.md").write_text("# Alpha\nOrbital booster valve baseline.\n", encoding="utf-8")
        hold_wiki_embed = threading.Event()
        hold_wiki_embed.set()

        def wiki_gated_embed(texts: list[str]) -> NDArray[np.float32]:
            if any("HoldSyncCard" in t for t in texts):
                hold_wiki_embed.wait(timeout=5.0)
            return topic_embed(texts)

        async def _run_wiki_edges() -> None:
            async with runtime_lifespan(
                cfg_wiki, live=True, wait_for_ready=True, embed_fn=wiki_gated_embed, lm=create_lm(cfg_wiki)
            ) as rt:
                cid = int((await arecall_payload(rt, "orbital", top_k=1))["results"][0]["chunk_id"])
                assert cfg_wiki.corpus_root is not None and cfg_wiki.db_path is not None
                hits = hydrate_chunk_ids(
                    get_retrieval_index(rt), [(cid, 1.0)], cfg_wiki.corpus_root, conn=cfg_wiki.db_path
                )

                bad_wiki_cases: list[dict[str, Any]] = [
                    {"slug": "s", "title": "### ", "body": "B"},
                    {"slug": "s", "title": "T", "body": "B", "wait_for_sync": "yes"},
                    {"slug": "s", "title": "T", "body": "B", "sync_timeout": float("nan")},
                    {"slug": "s", "title": "T", "body": "B", "sync_timeout": -0.5},
                    {"slug": "s", "title": "T", "body": "B", "source_chunk_ids": "123"},
                    {"slug": "s", "title": "T", "body": "B", "source_chunk_ids": [999999]},
                ]
                for kwargs in bad_wiki_cases:
                    with pytest.raises(YawRuntimeError) as exc_w:
                        await write_wiki_and_sync(rt, **kwargs)
                    assert exc_w.value.code == "INVALID_INPUT"

                # Duplicate source_chunk_ids deduped + sync_timeout=0.0 hits remaining <= 0.0
                dedup_res = await write_wiki_and_sync(
                    rt,
                    slug="dedup-card",
                    title="Dedup Card",
                    body="Deduped source.",
                    source_chunk_ids=[cid, cid],
                    wait_for_sync=True,
                    sync_timeout=0.0,
                )
                assert dedup_res["changed"] is True and dedup_res["synced"] is False

                # sync_timeout=0.05 TimeoutError branch while embed is held
                hold_wiki_embed.clear()
                tmo_res = await write_wiki_and_sync(
                    rt,
                    slug="tmo-card",
                    title="HoldSyncCard",
                    body="HoldSyncCard timeout body.",
                    wait_for_sync=True,
                    sync_timeout=0.05,
                )
                assert tmo_res["synced"] is False and tmo_res["card_queued"] is True

                # _process_scout_item edges: all-stale, inactive runtime, deactivated during lm_sem / after synthesis
                assert rt.lm is not None
                stale_passage = replace(hits[0], stale_on_disk=True)
                await rt_scout.process_scout_item(rt, ("q", (stale_passage,), (), rt.index_generation, None), rt.lm)

                # Trigger _await_wiki_card_sync stop_event exit + process_scout_item inactive branches
                async def _stop_soon() -> None:
                    await asyncio.sleep(0.05)
                    rt.stop_event.set()
                    for w in tuple(rt.reconcile_waiters):
                        w.set()

                stopper = asyncio.create_task(_stop_soon())
                stop_res = await write_wiki_and_sync(
                    rt,
                    slug="stop-card",
                    title="HoldSyncCardStop",
                    body="HoldSyncCard stop body.",
                    wait_for_sync=True,
                    sync_timeout=5.0,
                )
                await stopper
                assert stop_res["synced"] is False

                await rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)

                # Deactivated inside lm_sem & after synthesize_scout_card
                rt.stop_event.clear()
                rt.lifecycle = "ready"
                _, _, lm_sem = rt_state.ensure_async_primitives(rt)
                await lm_sem.acquire()
                t_sem = asyncio.create_task(
                    rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)
                )
                await asyncio.sleep(0.02)
                rt.lifecycle = "stopping"
                lm_sem.release()
                await t_sem

                rt.lifecycle = "ready"

                def _deactivating_scout(*_a: Any, **_kw: Any) -> tuple[str, str, str, str, tuple[int, ...]]:
                    rt.lifecycle = "stopping"
                    return ("x", "X", "Body", "note", (cid,))

                with monkeypatch.context() as mp:
                    mp.setattr(rt_scout, "synthesize_scout_card", _deactivating_scout)
                    await rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)

                # run_scout_worker with on_error=None records runtime error
                rt.lifecycle = "ready"
                q_err: asyncio.Queue[yaw_runtime.ScoutQueueItem] = asyncio.Queue()
                await q_err.put(("q", hits, (), rt.index_generation, None))
                with monkeypatch.context() as mp:
                    mp.setattr(
                        rt_scout,
                        "synthesize_scout_card",
                        lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("worker no cb")),
                    )
                    with pytest.raises(TypeError, match="worker no cb"):
                        await rt_scout.run_scout_worker(rt, q_err, rt.lm, on_error=None)
                assert rt.lifecycle == "error"
                assert rt.last_error is not None and "worker no cb" in rt.last_error

        try:
            asyncio.run(_run_wiki_edges())
        finally:
            hold_wiki_embed.set()
    finally:
        srv.shutdown()
        srv.server_close()


def test_lazy_librarian_staleness_dedup_nonclobber_and_next_hydration(tmp_path: Path) -> None:
    from cocoindex.connectorkits.fingerprint import fingerprint_str

    from yaw.wiki import WikiCardSource, read_wiki_card, write_wiki_card

    prompts_seen: list[str] = []
    replies: list[dict[str, str]] = []

    def _chat_handler(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        prompts_seen.append(msgs_json)
        assert replies, "Unexpected scout LM call with exhausted reply script"
        fields = dict(replies.pop(0))
        if "[chunk_id=" not in fields["body"]:
            cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]\s+\((?!wiki:)", msgs_json)))
            assert len(cids) >= 2, f"Expected >=2 primary [chunk_id=<int>] in scout prompt: {msgs_json}"
            fields["body"] = f"{fields['body']} [chunk_id={cids[0]}] [chunk_id={cids[-1]}]"
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_chat_handler)
    try:
        cfg = replace(
            _cfg(tmp_path / "lazy_lib"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "lazy_lib" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)

        source_body = "# Core Spec\nApollo thruster primary valve operates at nominal pressure."
        (cfg.corpus_root / "core.md").write_text(source_body + "\n", encoding="utf-8")
        (cfg.corpus_root / "hop.md").write_text(
            "# Secondary Valve Hop\nSecondary bypass manifold links to Core Spec thruster assembly.\n",
            encoding="utf-8",
        )
        for k in range(3):
            (cfg.corpus_root / f"bg_{k}.md").write_text(
                f"# Archive {k}\nUnrelated calibration log entry {k}.\n",
                encoding="utf-8",
            )
        core_hash = fingerprint_str(source_body).hex()
        write_wiki_card(
            cfg.wiki_root,
            "human-fresh",
            "Human Fresh",
            "Authoritative human card mentioning Apollo thruster valve.",
            sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash=core_hash)],
        )
        write_wiki_card(
            cfg.wiki_root,
            "stale-target",
            "Stale Target",
            "Outdated card referencing drifted Apollo thruster file.",
            sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash="0" * 64)],
        )

        # 1. Read-time lazy wiki card staleness in arecall_payload, aread_chunk_payload, aexpand_neighbors_payload
        async def _verify_read_time_staleness() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
                rec = await arecall_payload(rt, "Outdated card referencing drifted Apollo", top_k=5)
                stale_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "wiki:stale-target.md"]
                fresh_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "wiki:human-fresh.md"]
                assert stale_hits and stale_hits[0].get("stale") is True and stale_hits[0]["text"] == ""
                if fresh_hits:
                    assert "stale" not in fresh_hits[0]
                stale_cid = int(stale_hits[0]["chunk_id"])
                read_stale = await aread_chunk_payload(rt, stale_cid)
                assert read_stale["results"][0].get("stale") is True and read_stale["results"][0]["text"] == ""
                fresh_cid = next(
                    int(rt.retrieval_index.chunk_ids[i])
                    for i in range(rt.retrieval_index.size)
                    if rt.retrieval_index.rel_path_at(i) == "core.md"
                )
                neighbors = await aexpand_neighbors_payload(rt, fresh_cid, top_k=6)
                for item in neighbors["results"]:
                    if item["source"]["rel_posix_path"] == "wiki:stale-target.md":
                        assert item.get("stale") is True and item["text"] == ""

                # Transitive stale source: write_wiki_and_sync rejects a wiki: card whose cited corpus file drifted
                with pytest.raises(YawRuntimeError) as exc_trans_stale:
                    await write_wiki_and_sync(
                        rt,
                        slug="cite-stale-wiki",
                        title="Cite Stale Wiki",
                        body="Depends on drifted card.",
                        source_chunk_ids=[stale_cid],
                    )
                assert exc_trans_stale.value.code == "CONSISTENCY_ERROR"

                # prepare_scout_context hydrates fresh next_candidates, excludes stale wiki:, and maps H1 source_titles
                assert cfg.corpus_root is not None and cfg.db_path is not None
                top_hp = hydrate_chunk_ids(rt.retrieval_index, [(fresh_cid, 1.0)], cfg.corpus_root, conn=cfg.db_path)
                hop_cid = next(
                    int(rt.retrieval_index.chunk_ids[i])
                    for i in range(rt.retrieval_index.size)
                    if rt.retrieval_index.rel_path_at(i) == "hop.md"
                )
                ctx_passages, ctx_slugs, ctx_titles = prepare_scout_context(
                    rt, top_hp, ((hop_cid, 0.8), (stale_cid, 0.7))
                )
                ctx_rels = [hp.pointer.rel_posix_path for hp in ctx_passages]
                assert "core.md" in ctx_rels and "hop.md" in ctx_rels
                assert "wiki:stale-target.md" not in ctx_rels
                assert {"human-fresh", "stale-target"} <= set(ctx_slugs)
                assert ctx_titles.get(fresh_cid) == "Core Spec"
                assert ctx_titles.get(hop_cid) == "Secondary Valve Hop"

                # prepare_scout_context caps oversized fresh_top and next_candidates at max(chunk_size * 2, 2000)
                budget = max(cfg.chunk_size * 2, 2000)
                oversized_hp = replace(top_hp[0], text="X" * (budget + 500))
                bounded_passages, _, _ = prepare_scout_context(rt, [oversized_hp], ((hop_cid, 0.8),))
                assert all(len(hp.text) <= budget for hp in bounded_passages)
                assert len(bounded_passages[0].text) == budget

        asyncio.run(_verify_read_time_staleness())

        # 2. Live scout: query dedup per index_generation, non-clobber of human-fresh card,
        #    refresh of stale-target, and hallucinated [chunk_id=999999] rejection
        assert cfg.wiki_root is not None
        wiki_dir = cfg.wiki_root

        async def _verify_scout_lifecycle() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                assert rt.scout_queue is not None
                replies.append(
                    {
                        "slug": "human-fresh",
                        "pref_label": "Scout Overwrite Attempt",
                        "alt_labels": "none",
                        "related_titles": "Core Spec",
                        "kind": "concept",
                        "body": "OVERWRITE_SHOULD_BE_BLOCKED",
                    }
                )
                q1 = "Outdated card referencing drifted Apollo"
                p1 = await arecall_payload(rt, q1, top_k=3)
                assert p1.get("card_queued") is True
                p1_dup = await arecall_payload(rt, q1.upper(), top_k=3)
                assert "card_queued" not in p1_dup
                await wait_for_scout_idle(rt, timeout=10.0)
                assert "OVERWRITE_SHOULD_BE_BLOCKED" not in read_wiki_card(wiki_dir, "human-fresh")
                assert "Authoritative human card" in read_wiki_card(wiki_dir, "human-fresh")
                assert "human-fresh" in prompts_seen[-1]

                replies.append(
                    {
                        "slug": "bogus-cite",
                        "pref_label": "Bogus Cite",
                        "alt_labels": "none",
                        "related_titles": "none",
                        "kind": "concept",
                        "body": "Claims phantom source [chunk_id=999999].",
                    }
                )
                p_bogus = await arecall_payload(rt, "Calibration log entry manifold booster", top_k=1)
                assert p_bogus.get("card_queued") is True
                await wait_for_scout_idle(rt, timeout=10.0)
                assert not (wiki_dir / "bogus-cite.md").exists()

                gen_before = rt.index_generation
                assert cfg.corpus_root is not None
                (cfg.corpus_root / "gen_bump.md").write_text(
                    "# Gen Bump\nGeneration bump forces scout dedup cache reset.\n",
                    encoding="utf-8",
                )
                deadline = time.monotonic() + 15.0
                while rt.index_generation == gen_before:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.05)

                replies.append(
                    {
                        "slug": "stale-target",
                        "pref_label": "Refreshed Stale Target",
                        "alt_labels": "drifted apollo alias",
                        "related_titles": "Core Spec",
                        "kind": "synthesis",
                        "body": "Refreshed grounded synthesis from current core.",
                    }
                )
                p1_after_bump = await arecall_payload(rt, q1, top_k=3)
                assert p1_after_bump.get("card_queued") is True
                await wait_for_scout_idle(rt, timeout=15.0)
                assert "Refreshed grounded synthesis" in read_wiki_card(wiki_dir, "stale-target")

                chat_count_before_obsolete = int(state["chat"])
                seen_gen_before = rt.scout_seen_gen
                seen_queries_before = set(rt.scout_seen_queries)
                assert rt.lm is not None
                await rt_scout.process_scout_item(rt, ("obsolete gen", (), (), 0, None), rt.lm)
                assert state["chat"] == chat_count_before_obsolete

                assert cfg.db_path is not None
                db_path_lag = cfg.db_path
                corpus_root_lag = cfg.corpus_root

                async def _lagging_arecall_core(
                    *_a: Any, **_kw: Any
                ) -> tuple[Any, Any, tuple[Any, ...], dict[int, str], int]:
                    hp_lag = hydrate_chunk_ids(
                        get_retrieval_index(rt),
                        [(int(rt.retrieval_index.chunk_ids[0]), 1.0)],
                        corpus_root_lag,
                        conn=db_path_lag,
                        wiki_root=wiki_dir,
                    )[0]
                    sr_lag = yaw_runtime.SearchResult(
                        ((int(rt.retrieval_index.chunk_ids[0]), 0.1),), -1.0, 0.1, 0.1, 1.0, 1
                    )
                    return get_retrieval_index(rt), sr_lag, (hp_lag,), {}, 0

                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(rt_queries, "_arecall_core", _lagging_arecall_core)
                    lag_payload = await arecall_payload(rt, "lagging gen zero query", top_k=1)
                assert "card_queued" not in lag_payload
                assert rt.scout_seen_gen == seen_gen_before
                assert rt.scout_seen_queries == seen_queries_before

        asyncio.run(_verify_scout_lifecycle())
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("queue_maxsize", [1, 2])
def test_gate_g1_concurrent_call_on_loop_and_aask_runtime_no_deadlock(tmp_path: Path, queue_maxsize: int) -> None:
    cfg_base = _cfg(tmp_path / f"g1_q{queue_maxsize}", queue_maxsize=queue_maxsize)
    assert cfg_base.corpus_root is not None
    cfg_base.corpus_root.mkdir(parents=True)
    (cfg_base.corpus_root / "alpha.md").write_text(
        "# Alpha Booster\nOrbital booster valve pressure limit is 42 bar.\n",
        encoding="utf-8",
    )
    (cfg_base.corpus_root / "beta.md").write_text(
        "# Beta Turbine\nSee Alpha Booster. Auxiliary turbine runs at 1800 rpm.\n",
        encoding="utf-8",
    )

    cid_re = re.compile(r"\[chunk_id=(\d+)\]")

    def _g1_chat(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        tool_count = sum(1 for m in msgs if m.get("role") == "tool")
        cids = [int(m) for m in cid_re.findall(json.dumps(msgs))]
        if tool_count == 0:
            return 200, tool_reply(
                "Search and grep",
                [
                    {"name": "search_passages", "args": {"query": "Orbital booster", "top_k": 2}},
                    {"name": "lexical_grep", "args": {"query": "turbine", "top_k": 2}},
                ],
            )
        if tool_count <= 2 and cids:
            return 200, tool_reply(
                "Expand and read",
                [
                    {"name": "expand_neighbors", "args": {"chunk_id": cids[0], "top_k": 2}},
                    {"name": "read_chunk", "args": {"chunk_id": cids[0]}},
                ],
            )
        return 200, tool_reply(
            "Submit",
            [{"name": "submit", "args": {"answer": f"42 bar [chunk_id={cids[0]}]"}}],
        )

    srv, state = start_wire_replay_server(chat_responder=_g1_chat)
    try:
        cfg = replace(cfg_base, base_url=state["base_url"])
        rt_holder: list[YawRuntime] = []

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                rt_holder.append(rt)
                # Re-entrancy inside rt.async_loop thread must fail fast with CONSISTENCY_ERROR
                with pytest.raises(YawRuntimeError) as exc_reentrant:
                    call_on_loop(rt, arecall_payload(rt, "Orbital booster", top_k=1))
                assert exc_reentrant.value.code == "CONSISTENCY_ERROR"

                # Concurrent ThreadPoolExecutor(4) calling admitted QA tools + arecall_payload under queue_maxsize=1..2
                tools = make_qa_tools(rt, allow_scout=False, _admitted=True)

                def _worker(idx: int) -> str:
                    out = str(tools[idx % 2].func("Orbital booster" if idx % 2 == 0 else "turbine", top_k=2))
                    rec = call_on_loop(
                        rt, arecall_payload(rt, "Orbital booster", top_k=1, allow_scout=False, _admitted=True)
                    )
                    assert len(rec["results"]) == 1
                    return out

                def _run_pool() -> list[str]:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        return [f.result() for f in [pool.submit(_worker, i) for i in range(4)]]

                pool_outs = await asyncio.to_thread(_run_pool)
                assert all("[chunk_id=" in o for o in pool_outs)

                # Concurrent aask_runtime episodes under tight queue_maxsize=1..2 avoid deadlock or BUSY starvation
                qa_tasks = [asyncio.create_task(aask_runtime(rt, f"Question {i}?")) for i in range(queue_maxsize)]
                qa_results = await asyncio.gather(*qa_tasks)
                assert len(qa_results) == queue_maxsize
                assert all("42 bar" in r.answer for r in qa_results)

        asyncio.run(_run())
        # Closed/stopped loop rejects call_on_loop with NOT_READY
        with pytest.raises(YawRuntimeError) as exc_closed:
            call_on_loop(rt_holder[0], arecall_payload(rt_holder[0], "Orbital booster", top_k=1))
        assert exc_closed.value.code == "NOT_READY"
    finally:
        srv.shutdown()
        srv.server_close()


def test_gate_g2_skos_vocabulary_gap_citation_edge_and_pass2_lift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g2_topics: tuple[tuple[str, ...], ...] = (
        ("prompt", "lengths", "requests", "variable"),
        ("continuous", "batching", "iteration", "scheduling"),
        ("unrelated", "archive", "telemetry", "mineral"),
        ("static", "padding", "uneven", "buffer"),
        ("glacier", "fjord"),
        ("cobalt", "quartz"),
        ("obsidian", "arctic"),
    )

    def g2_embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=64, topics=g2_topics, weight=3.0, noise_scale=0.0002)

    cid_re = re.compile(r"\[chunk_id=(\d+)\]\s+\(continuous_batching\.md:")

    def _g2_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        m = cid_re.search(msgs_json)
        assert m is not None, f"Expected continuous_batching.md chunk_id in scout prompt: {msgs_json}"
        cb_cid = int(m.group(1))
        fields = {
            "slug": "continuous-batching-uneven-prompts",
            "pref_label": "Continuous Batching for Uneven Prompt Lengths",
            "alt_labels": "uneven prompt lengths, variable prompt length batching",
            "related_titles": "Continuous Batching",
            "kind": "concept",
            "body": (
                f"Continuous batching handles uneven prompt lengths via iteration-level scheduling [chunk_id={cb_cid}]."
            ),
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_g2_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "g2_skos"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "g2_skos" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)

        # Target corpus doc omits "uneven", "prompt", "lengths", and "requests" completely
        (cfg.corpus_root / "continuous_batching.md").write_text(
            "# Continuous Batching\n"
            "Iteration-level scheduling packs incoming decoder items into active slots without fixed barriers.\n",
            encoding="utf-8",
        )
        # 9 distractors share "uneven" (df=9 > d_query=8) with balanced topics so p1_rank > 1 deterministically
        ortho = ("glacier fjord", "cobalt quartz", "obsidian arctic")
        for i in range(9):
            (cfg.corpus_root / f"distractor_{i}.md").write_text(
                f"# Static Padding Notes {i}\nUneven buffer padding wastes static slot capacity {ortho[i % 3]} {i}.\n",
                encoding="utf-8",
            )
        (cfg.corpus_root / "distractor_9.md").write_text(
            "# Archive Record 9\nUnrelated archive telemetry mineral log 9.\n",
            encoding="utf-8",
        )

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=g2_embed, lm=create_lm(cfg)
            ) as rt:
                # Reload scout predictor cleanly (uncompiled -> ReAct still carries all 4 tools in instructions)
                assert resolve_scout_path(cfg) is None
                assert rt.scout_predictor is None
                reloaded = reload_scout_predictor(rt)
                assert isinstance(reloaded, dspy.ReAct)
                assert reloaded.react.signature is not None
                for tool_name in ("search_passages", "lexical_grep", "expand_neighbors", "read_chunk"):
                    assert tool_name in reloaded.react.signature.instructions

                # Pass-1: vocabulary-gap query has weak certainty (coverage < 0.5) and ranks continuous_batching.md > 1
                p1 = await arecall_payload(rt, "uneven prompt lengths", top_k=3)
                assert p1.get("card_queued") is True
                p1_corpus = [
                    r["source"]["rel_posix_path"]
                    for r in p1["results"]
                    if not str(r["source"]["rel_posix_path"]).startswith("wiki:")
                ]
                p1_rank = (
                    p1_corpus.index("continuous_batching.md") + 1
                    if "continuous_batching.md" in p1_corpus
                    else len(p1_corpus) + 1
                )
                assert p1_rank > 1, f"Expected Pass-1 vocabulary gap rank > 1, got {p1_corpus}"

                # Drain scout + await live CocoIndex watch & citation_graph rebuild
                assert await wait_for_scout_idle(rt, timeout=30.0) is True
                assert lint_wiki(cfg).ok is True

                # Verify SKOS card content and real citation_graph edge wiki: -> continuous_batching.md
                card_text = read_wiki_entry(rt, "continuous-batching-uneven-prompts")
                assert "**Aliases (`skos:altLabel`):**" in card_text
                assert "**Related (`skos:related`):** Continuous Batching" in card_text
                assert "[chunk_id=" in card_text

                idx = get_retrieval_index(rt)
                wiki_rel = "wiki:continuous-batching-uneven-prompts.md"
                assert wiki_rel in idx.distinct_paths
                wiki_di = idx.distinct_paths.index(wiki_rel)
                cb_di = idx.distinct_paths.index("continuous_batching.md")
                assert idx.citation_graph is not None
                cg = idx.citation_graph
                wiki_positions = np.flatnonzero(idx.path_idx == wiki_di).tolist()
                targets = [dst for pos in wiki_positions for dst in cg.fx[cg.fi[pos] : cg.fi[pos + 1]].tolist()]
                assert cb_di in targets, f"Expected citation_graph edge {wiki_rel} -> continuous_batching.md"

                # Pass-2: same query lifts ground-truth corpus doc strictly higher via SKOS bridge + citation diffusion
                p2 = await arecall_payload(rt, "uneven prompt lengths", top_k=3)
                p2_corpus = [
                    r["source"]["rel_posix_path"]
                    for r in p2["results"]
                    if not str(r["source"]["rel_posix_path"]).startswith("wiki:")
                ]
                assert "continuous_batching.md" in p2_corpus
                p2_rank = p2_corpus.index("continuous_batching.md") + 1
                assert p2_rank < p1_rank, f"Expected Pass-2 rank lift ({p1_rank} -> {p2_rank}), got {p2_corpus}"
                assert p2_rank == 1

            # wait_for_scout_idle raises immediately on scout_task crash instead of timing out
            def _boom(*_a: Any, **_kw: Any) -> Any:
                raise TypeError("immediate scout worker crash")

            monkeypatch.setattr(rt_scout, "synthesize_scout_card", _boom)
            raised_in_wait = False
            with pytest.raises(TypeError, match="immediate scout worker crash"):
                async with runtime_lifespan(
                    cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=g2_embed, lm=create_lm(cfg)
                ) as rt_crash:
                    p_crash = await arecall_payload(rt_crash, "trigger crash probe", top_k=1)
                    assert p_crash.get("card_queued") is True
                    try:
                        await wait_for_scout_idle(rt_crash, timeout=10.0)
                    except TypeError:
                        raised_in_wait = True
                        raise
            assert raised_in_wait is True

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_raw_root_empty_corpus_wiki_provenance_and_make_runtime_tools(tmp_path: Path) -> None:
    from yaw.wiki import write_raw_note

    raw_dir = tmp_path / "raw_ws" / ".yaw" / "raw"
    wiki_dir = tmp_path / "raw_ws" / "wiki"

    def _qa_raw_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = req.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "cryo valve 1.9 Kelvin"}}])
        joined = json.dumps(msgs)
        m = re.search(r"\[chunk_id=(\d+)\]\s+\(raw:preseed/session-a\.md:", joined)
        assert m is not None, f"Expected raw:preseed/session-a.md in tool output: {joined}"
        cid = int(m.group(1))
        return 200, tool_reply(
            "Submit",
            [{"name": "submit", "args": {"answer": f"It operates at 1.9 Kelvin [chunk_id={cid}]."}}],
        )

    srv, state = start_wire_replay_server(chat_responder=_qa_raw_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "raw_ws"),
            base_url=state["base_url"],
            qa_model="openai/mock-qa",
            wiki_root=wiki_dir,
            raw_root=raw_dir,
        )
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        wiki_dir.mkdir(parents=True)
        raw_dir.mkdir(parents=True)
        assert yaw_runtime.resolve_raw_root(cfg) == raw_dir

        raw_path, changed = write_raw_note(
            raw_dir,
            "preseed/session-a",
            "Session Alpha",
            "Helium thruster cryo valve operates at 1.9 Kelvin.",
            kind="session",
        )
        assert changed is True and raw_path.is_file()

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg), enable_scout=False
            ) as rt:
                assert rt.lifecycle == "ready"
                assert get_retrieval_index(rt).size >= 1

                rec = await arecall_payload(rt, "cryo valve 1.9 Kelvin", top_k=3)
                raw_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "raw:preseed/session-a.md"]
                assert raw_hits and "1.9 Kelvin" in raw_hits[0]["text"]
                assert "stale" not in raw_hits[0]
                raw_cid = int(raw_hits[0]["chunk_id"])

                read_raw = await aread_chunk_payload(rt, raw_cid)
                assert "1.9 Kelvin" in read_raw["results"][0]["text"]
                grep_raw = await alexical_grep_payload(rt, "Kelvin", top_k=2)
                assert any(r["chunk_id"] == raw_cid for r in grep_raw["results"])

                qa_res = await aask_runtime(rt, "What temperature does the helium thruster cryo valve operate at?")
                assert "1.9 Kelvin" in qa_res.answer
                assert qa_res.passages and qa_res.passages[0].pointer.rel_posix_path == "raw:preseed/session-a.md"
                assert qa_res.citations and "raw:preseed/session-a.md" in qa_res.citations[0]

                bad_wait_flag: Any = "yes"
                with pytest.raises(YawRuntimeError) as exc_bad_raw:
                    await yaw_runtime.write_raw_and_sync(
                        rt,
                        slug="bad-raw",
                        title="T",
                        body="B",
                        wait_for_sync=bad_wait_flag,
                    )
                assert exc_bad_raw.value.code == "INVALID_INPUT"

                live_raw = await yaw_runtime.write_raw_and_sync(
                    rt,
                    slug="live/session-b",
                    title="Session Beta",
                    body="Orbital booster gimbal telemetry note.",
                    kind="session",
                    wait_for_sync=True,
                )
                assert live_raw["changed"] is True and live_raw["synced"] is True
                assert live_raw["card_queued"] is False
                assert live_raw["rel_path"] == "raw:live/session-b.md"
                assert "raw:live/session-b.md" in get_retrieval_index(rt).doc_titles

                tmo_raw = await yaw_runtime.write_raw_and_sync(
                    rt,
                    slug="live/session-timeout",
                    title="Session Timeout",
                    body="Timeout check note.",
                    wait_for_sync=True,
                    sync_timeout=0.0,
                )
                assert tmo_raw["changed"] is True and tmo_raw["synced"] is False and tmo_raw["card_queued"] is True

                synth = await write_wiki_and_sync(
                    rt,
                    slug="synth-cryo",
                    title="Synth Cryo",
                    body=f"Synthesized cryo summary [chunk_id={raw_cid}].",
                    source_chunk_ids=[raw_cid],
                    wait_for_sync=True,
                )
                assert synth["changed"] is True and synth["synced"] is True
                assert lint_wiki(cfg).ok is True

                rt_tools = yaw_runtime.make_runtime_tools(rt, allow_scout=False)
                assert [getattr(fn, "__name__", "") for fn in rt_tools] == [
                    "search_passages",
                    "lexical_grep",
                    "expand_neighbors",
                    "read_chunk",
                ]
                search_fn = rt_tools[0]
                s_out = await asyncio.to_thread(search_fn, "cryo valve 1.9 Kelvin")
                assert "raw:preseed/session-a.md" in s_out and "[STALE ON DISK]" not in s_out
                assert "Title: Session Alpha" not in s_out

                # include_title=True surfaces Title: <H1> on tool outputs and scout tools keep RUNTIME_TOOL_ARG_DESCS
                titled_tools = yaw_runtime.make_runtime_tools(rt, allow_scout=False, include_title=True)
                titled_out = await asyncio.to_thread(titled_tools[0], "cryo valve 1.9 Kelvin")
                assert "Title: Session Alpha\n" in titled_out
                titled_read = await asyncio.to_thread(titled_tools[3], raw_cid)
                assert "Title: Session Alpha\n" in titled_read
                assert format_recall_text(rec, include_title=True).count("Title: Session Alpha\n") == 1
                # Already prefixed body is not double-prefixed
                prefixed_payload = {
                    "results": [
                        {
                            "chunk_id": raw_cid,
                            "score": 1.0,
                            "text": "Title: Session Alpha\nBody line.",
                            "source": {
                                "rel_posix_path": "raw:preseed/session-a.md",
                                "start_line": 1,
                                "end_line": 2,
                                "title": "Session Alpha",
                            },
                        }
                    ]
                }
                assert format_recall_text(prefixed_payload, include_title=True).count("Title: Session Alpha") == 1

                assert yaw_runtime.RUNTIME_TOOL_ARG_DESCS is rt_state.RUNTIME_TOOL_ARG_DESCS
                scout_dspy_tools, _ = rt_scout._build_scout_dspy_tools_and_predictor(rt, None)
                assert len(scout_dspy_tools) == 4
                for tool_obj, expected_desc in zip(scout_dspy_tools, rt_state.RUNTIME_TOOL_ARG_DESCS, strict=True):
                    assert tool_obj.arg_desc == expected_desc
                assert await wait_for_scout_idle(rt, timeout=None) is True

                # Drift on raw_root note marks both raw: hit and dependent wiki: card stale on disk
                raw_path.write_text("# Session Alpha\nMutated offline without reindexing.\n", encoding="utf-8")
                drifted = await arecall_payload(rt, "cryo valve", top_k=5)
                by_rel = {r["source"]["rel_posix_path"]: r for r in drifted["results"]}
                assert by_rel["raw:preseed/session-a.md"].get("stale") is True
                assert by_rel["raw:preseed/session-a.md"]["text"] == ""
                assert by_rel["wiki:synth-cryo.md"].get("stale") is True
                assert by_rel["wiki:synth-cryo.md"]["text"] == ""
                assert lint_wiki(cfg).ok is False

                with pytest.raises(YawRuntimeError) as exc_stale_raw:
                    await write_wiki_and_sync(
                        rt,
                        slug="stale-raw-ref",
                        title="Stale Raw Ref",
                        body="Should fail.",
                        source_chunk_ids=[raw_cid],
                    )
                assert exc_stale_raw.value.code == "CONSISTENCY_ERROR"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_burst_scout_writes_all_cards_across_index_generation_bumps_and_queue_full_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    burst_count = 6
    burst_topics: tuple[tuple[str, ...], ...] = tuple(
        (f"bursttoken{i}", f"sector{i}", f"module{i}") for i in range(burst_count)
    ) + (("calibration", "mineral", "archive", "telemetry"),)

    def _burst_embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=64, topics=burst_topics, weight=0.6, noise_scale=0.05)

    chat_gate = threading.Event()
    gen_state: dict[str, Any] = {"rt": None, "gen_initial": 0, "calls": 0}

    def _burst_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chat_gate.wait(timeout=15.0)
        call_idx = gen_state["calls"]
        gen_state["calls"] += 1
        # Wait on the 2nd scout item until CocoIndex live-syncs card 0 and bumps index_generation
        if call_idx == 1 and (rt_obj := gen_state["rt"]) is not None:
            deadline = time.monotonic() + 15.0
            while rt_obj.index_generation <= gen_state["gen_initial"] and time.monotonic() < deadline:
                time.sleep(0.05)
        msgs_blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", msgs_blob)))
        assert len(cids) >= 2, f"Expected >=2 [chunk_id=<int>] in scout prompt: {msgs_blob}"
        m_tok = re.search(r"bursttoken(\d+)", msgs_blob, re.IGNORECASE)
        idx = int(m_tok.group(1)) if m_tok is not None else call_idx
        fields = {
            "slug": f"burst-card-{idx}",
            "pref_label": f"Burst Card {idx}",
            "alt_labels": f"burst alias {idx}, bursttoken{idx}",
            "related_titles": f"Burst Topic {idx}",
            "kind": "concept",
            "body": f"Grounded burst synthesis for topic {idx} [chunk_id={cids[0]}] [chunk_id={cids[-1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_burst_chat)
    try:
        cfg_default = _cfg(tmp_path / "burst_default", queue_maxsize=32, wiki_root=tmp_path / "burst_default" / "wiki")
        assert cfg_default.corpus_root is not None and cfg_default.wiki_root is not None
        cfg_default.corpus_root.mkdir(parents=True)
        cfg_default.wiki_root.mkdir(parents=True)
        for idx in range(burst_count):
            (cfg_default.corpus_root / f"burst_{idx}.md").write_text(
                f"# Burst Topic {idx}\n"
                f"Calibration mineral archive telemetry bursttoken{idx} in sector{idx} module{idx}.\n",
                encoding="utf-8",
            )
        # Distractor docs ensure weak certainty triggers scouting for all burst queries
        for d in range(8):
            (cfg_default.corpus_root / f"bg_{d}.md").write_text(
                f"# Archive {d}\nCalibration mineral archive telemetry log entry {d}.\n",
                encoding="utf-8",
            )
        cfg = replace(cfg_default, base_url=state["base_url"])

        async def _verify_burst() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=_burst_embed, lm=create_lm(cfg)
            ) as rt:
                assert rt.scout_queue is not None
                assert rt.scout_queue.maxsize == 128
                gen_initial = rt.index_generation
                gen_state["rt"] = rt
                gen_state["gen_initial"] = gen_initial

                # QueueFull logs explicit warning and does not poison scout_seen_queries
                # Run before burst writes while wiki_root is empty so no watcher reload races gen_initial
                orig_q = rt.scout_queue
                tiny_q: asyncio.Queue[yaw_runtime.ScoutQueueItem] = asyncio.Queue(maxsize=1)
                tiny_q.put_nowait(("dummy", (), (), gen_initial, None))
                rt.scout_queue = tiny_q
                runtime_logger = logging.getLogger("yaw.runtime")
                caplog.clear()
                caplog.set_level(logging.WARNING, logger="yaw.runtime")
                runtime_logger.addHandler(caplog.handler)
                try:
                    full_query = "calibration mineral archive telemetry"
                    full_payload = await arecall_payload(rt, full_query, top_k=1)
                    assert "card_queued" not in full_payload
                    assert full_query.casefold() not in rt.scout_seen_queries
                    assert any(
                        "Scout queue full (maxsize=1); skipped query." in rec.getMessage()
                        for rec in caplog.records
                        if rec.levelno == logging.WARNING
                    )
                finally:
                    runtime_logger.removeHandler(caplog.handler)
                    rt.scout_queue = orig_q

                # Queue all 6 burst queries while scout worker is gated on item 0
                for idx in range(burst_count):
                    payload = await arecall_payload(
                        rt, f"calibration mineral archive telemetry bursttoken{idx}", top_k=1
                    )
                    assert payload.get("card_queued") is True, f"Query {idx} was not queued: {payload}"
                assert rt.scout_queue.qsize() >= burst_count - 1

                chat_gate.set()
                assert await wait_for_scout_idle(rt, timeout=30.0) is True
                assert rt.index_generation > gen_initial

                assert cfg.wiki_root is not None
                titles = get_retrieval_index(rt).doc_titles
                for idx in range(burst_count):
                    assert (cfg.wiki_root / f"burst-card-{idx}.md").is_file()
                    assert f"wiki:burst-card-{idx}.md" in titles
                assert lint_wiki(cfg).ok is True

                # await_wiki_paths_synced raises rt.pipeline.error on raw: paths when raise_on_failure=True
                rt.pipeline.error = YawRuntimeError("CONSISTENCY_ERROR", "raw sync boom")
                try:
                    with pytest.raises(YawRuntimeError, match="raw sync boom"):
                        await rt_scout.await_wiki_paths_synced(
                            rt,
                            (make_raw_rel_path("raw_boom.md"),),
                            1.0,
                            asyncio.Event(),
                            raise_on_failure=True,
                        )
                finally:
                    rt.pipeline.error = None

        asyncio.run(_verify_burst())
    finally:
        chat_gate.set()
        srv.shutdown()
        srv.server_close()


def test_runtime_lifespan_preserves_compiled_scout_instructions_without_tool_names(tmp_path: Path) -> None:
    scout_path = tmp_path / "compiled_scout.json"
    custom_instr = "Synthesize concise SKOS bridging notes grounded in verified passage IDs."
    compiled_pred = build_scout_predictor()
    assert compiled_pred.react.signature is not None
    compiled_pred.react.signature = compiled_pred.react.signature.with_instructions(custom_instr)
    compiled_pred.save(str(scout_path))

    captured_prompts: list[str] = []
    topics = (("xenon", "cryostat", "aperture"), ("distract", "archive", "padding"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=2.0, noise_scale=0.01)

    def _chat(_call_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        captured_prompts.append("\n".join(str(m.get("content", "")) for m in msgs))
        first_user = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", first_user)))
        assert len(cids) >= 2
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "compiled-instr-card",
                        "pref_label": "Xenon Cryostat Aperture",
                        "alt_labels": "quantum xenon telemetry",
                        "related_titles": "Xenon Cryostat",
                        "kind": "concept",
                        "body": (
                            f"Xenon cryostat aperture regulates telemetry [chunk_id={cids[0]}] [chunk_id={cids[-1]}]."
                        ),
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "ws"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "ws" / "wiki",
            compiled_scout_path=scout_path,
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "xenon.md").write_text(
            "# Xenon Cryostat\nXenon cryostat aperture regulates supercooled propulsion telemetry.\n",
            encoding="utf-8",
        )
        for idx in range(9):
            (cfg.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive Padding {idx}\nTelemetry calibration archive record {idx}.\n",
                encoding="utf-8",
            )

        async def _verify() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=_embed, lm=create_lm(cfg)) as rt:
                assert rt.scout_predictor is not None
                assert set(getattr(rt.scout_predictor, "tools", ())) >= {
                    "search_passages",
                    "lexical_grep",
                    "expand_neighbors",
                    "read_chunk",
                    "submit",
                }
                assert rt.scout_predictor.react.signature is not None
                assert rt.scout_predictor.react.signature.instructions == custom_instr

                dspy_tools, active_pred = rt_scout._build_scout_dspy_tools_and_predictor(rt, rt.scout_predictor)
                assert len(dspy_tools) == 4
                assert active_pred is not None and active_pred.react.signature is not None
                assert active_pred.react.signature.instructions == custom_instr

                no_tool_pred = build_scout_predictor()
                assert no_tool_pred.react.signature is not None
                no_tool_pred.react.signature = no_tool_pred.react.signature.with_instructions("Toolless instruction.")
                no_tool_pred.react.demos = [{"query": "q", "reasoning": "r"}]
                _, fallback_pred = rt_scout._build_scout_dspy_tools_and_predictor(rt, no_tool_pred)
                assert fallback_pred is not None and fallback_pred.react.signature is not None
                assert fallback_pred.react.signature.instructions != "Toolless instruction."
                for tool_name in ("search_passages", "lexical_grep", "expand_neighbors", "read_chunk"):
                    assert tool_name in fallback_pred.react.signature.instructions
                assert fallback_pred.react.demos == no_tool_pred.react.demos

                payload = await arecall_payload(rt, "quantum xenon telemetry", top_k=2, allow_scout=True)
                assert payload.get("card_queued") is True
                assert await wait_for_scout_idle(rt, timeout=15.0) is True

        asyncio.run(_verify())
        assert captured_prompts
        assert custom_instr in captured_prompts[0]
        assert (cfg.wiki_root / "compiled-instr-card.md").is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_scout_survives_concurrent_corpus_edit_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _chat_handler(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        m = re.search(r"\[chunk_id=(\d+)\]", msgs_json)
        cid = int(m.group(1)) if m is not None else 1
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": f"concurrent-card-{cid}",
                        "pref_label": "Concurrent Card",
                        "alt_labels": "concurrent alias",
                        "related_titles": "Beta Turbine",
                        "kind": "concept",
                        "body": f"Grounded reference [chunk_id={cid}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_chat_handler)
    try:
        cfg = replace(
            _cfg(tmp_path / "concurrent_scout"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "concurrent_scout" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
        wiki_dir = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_dir.mkdir(parents=True)
        alpha_path = cfg.corpus_root / "alpha.md"
        beta_path = cfg.corpus_root / "beta.md"
        alpha_path.write_text(
            "# Alpha Cryostat\nApollo lunar moon module regulates cryogenic purge.\n",
            encoding="utf-8",
        )
        beta_path.write_text(
            "# Beta Turbine\nQuartz arctic turbine telemetry manifold operates normally.\n",
            encoding="utf-8",
        )
        for idx in range(4):
            (cfg.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive {idx}\nGeology basalt limestone survey entry {idx}.\n",
                encoding="utf-8",
            )

        async def _verify() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                loop = asyncio.get_running_loop()
                _, _, lm_sem = rt_state.ensure_async_primitives(rt)
                context_prepared = asyncio.Event()
                orig_prepare = rt_scout.prepare_scout_context

                def _spy_prepare(
                    active_rt: YawRuntime,
                    passages: Any,
                    next_candidates: Any,
                ) -> tuple[Any, Any, Any]:
                    out = orig_prepare(active_rt, passages, next_candidates)
                    loop.call_soon_threadsafe(context_prepared.set)
                    return out

                monkeypatch.setattr(rt_scout, "prepare_scout_context", _spy_prepare)

                # Capture pre-edit passages to verify prepare_scout_context filters superseded chunks too
                pre_idx = get_retrieval_index(rt)
                alpha_cid = next(
                    int(pre_idx.chunk_ids[i]) for i in range(pre_idx.size) if pre_idx.rel_path_at(i) == "alpha.md"
                )
                assert cfg.corpus_root is not None and cfg.db_path is not None
                stale_alpha_hp = hydrate_chunk_ids(pre_idx, [(alpha_cid, 1.0)], cfg.corpus_root, conn=cfg.db_path)

                # 1. Hold async_lm_sem mid-flight while alpha.md is edited and reindexed (generation bump)
                gen_before = rt.index_generation
                await lm_sem.acquire()
                try:
                    p1 = await arecall_payload(rt, "armstrong commander", top_k=1)
                    assert p1.get("card_queued") is True
                    assert p1["results"][0]["source"]["rel_posix_path"] == "alpha.md"
                    await asyncio.wait_for(context_prepared.wait(), timeout=5.0)

                    alpha_path.write_text(
                        "# Alpha Cryostat\nOrbital booster valve specification regulates pressure.\n",
                        encoding="utf-8",
                    )
                    deadline = time.monotonic() + 15.0
                    while rt.index_generation == gen_before:
                        assert time.monotonic() < deadline
                        await asyncio.sleep(0.05)
                finally:
                    lm_sem.release()

                assert await wait_for_scout_idle(rt, timeout=15.0) is True
                assert rt.lifecycle == "ready"
                assert rt.last_error is None
                assert not (wiki_dir / f"concurrent-card-{alpha_cid}.md").exists()

                # Superseded passage from earlier generation is filtered out by prepare_scout_context
                superseded_passages, _, _ = orig_prepare(rt, stale_alpha_hp, ())
                assert superseded_passages == ()

                # 2. Hold async_lm_sem mid-flight while alpha.md is deleted before persistence
                context_prepared.clear()
                await lm_sem.acquire()
                try:
                    p2 = await arecall_payload(rt, "emergency calibration", top_k=1)
                    assert p2.get("card_queued") is True
                    assert p2["results"][0]["source"]["rel_posix_path"] == "alpha.md"
                    await asyncio.wait_for(context_prepared.wait(), timeout=5.0)
                    alpha_path.unlink()
                finally:
                    lm_sem.release()

                assert await wait_for_scout_idle(rt, timeout=15.0) is True
                assert rt.lifecycle == "ready"
                assert rt.last_error is None

                # Tier-0 recall keeps serving cleanly after concurrent scout skips
                live_recall = await arecall_payload(rt, "Quartz arctic turbine", top_k=2, allow_scout=False)
                assert any(r["source"]["rel_posix_path"] == "beta.md" for r in live_recall["results"])

        asyncio.run(_verify())
    finally:
        srv.shutdown()
        srv.server_close()


def test_fast_recall_skips_keff_and_single_pass_keff_hydration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaw.retrieval.search as yr_search

    cfg = _cfg(tmp_path, corpus_root=tmp_path / "corpus")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text(
        "# Doc A\nOrbital booster valve pressure log. Secondary telemetry reading confirms stability.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "b.md").write_text(
        "# Doc B\nOrbital booster cryogenic nozzle spec. Secondary helium purge check.\n",
        encoding="utf-8",
    )

    embed_calls: list[list[str]] = []

    def _counting_embed(texts: list[str]) -> NDArray[np.float32]:
        embed_calls.append(list(texts))
        return topic_embed(texts)

    fetch_calls = 0
    orig_fetch = yr_search.fetch_chunk_pointers

    def _counting_fetch(*args: Any, **kwargs: Any) -> Any:
        nonlocal fetch_calls
        fetch_calls += 1
        return orig_fetch(*args, **kwargs)

    monkeypatch.setattr(yr_search, "fetch_chunk_pointers", _counting_fetch)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=_counting_embed, lm=None) as rt:
            embed_calls.clear()
            fetch_calls_before = fetch_calls
            p_fast = await arecall_payload(rt, "Orbital booster valve", top_k=2, allow_scout=False, fast=True)
            assert len(p_fast["results"]) == 2
            assert len(embed_calls) == 1
            assert fetch_calls - fetch_calls_before == 0

            embed_calls.clear()
            fetch_before_keff = fetch_calls
            p_keff = await arecall_payload(rt, "Orbital booster valve", top_k=2, allow_scout=False, fast=False)
            assert len(p_keff["results"]) == 2
            assert len(embed_calls) == 2
            assert fetch_calls - fetch_before_keff == 1

    asyncio.run(_run())


def test_gate1_should_queue_recall_scout_facet_and_dispersion_triggers(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, corpus_root=tmp_path / "corpus")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "sharp.md").write_text(
        "# Apollo Lunar\nApollo lunar moon commander Armstrong record.\n", encoding="utf-8"
    )
    for idx in range(7):
        (cfg.corpus_root / f"orb_{idx}.md").write_text(
            f"# Orbital Stage {idx}\nOrbital booster specification note {idx}.\n", encoding="utf-8"
        )
    (cfg.corpus_root / "valve.md").write_text(
        "# Valve Reserve\nEmergency calibration valve archive.\n", encoding="utf-8"
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            _, sr_sharp, pass_sharp, _, _ = await rt_queries._arecall_core(rt, "Apollo lunar moon", top_k=1)
            assert should_queue_scout(sr_sharp, pass_sharp, query="Apollo lunar moon", index=idx) is False

            _, sr_facet, pass_facet, _, _ = await rt_queries._arecall_core(rt, "Apollo lunar valve", top_k=1)
            assert should_queue_scout(sr_facet, pass_facet, query="Apollo lunar valve", index=idx) is True

            _, sr_disp, pass_disp, _, _ = await rt_queries._arecall_core(rt, "Orbital booster specification", top_k=5)
            assert should_queue_scout(sr_disp, pass_disp, query="Orbital booster specification", index=idx) is True

    asyncio.run(_run())


def test_gate1_passive_navigation_harvesting_and_counterfactual_gates(tmp_path: Path) -> None:
    def _novelty_fail_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert len(cids) >= 2
        args = {
            "slug": "no-novelty",
            "pref_label": "No Novelty",
            "alt_labels": "orbital",
            "related_titles": "Orbital Note 0",
            "kind": "concept",
            "body": f"Repeats top hits only [chunk_id={cids[0]}] [chunk_id={cids[1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": args}])

    srv, state = start_wire_replay_server(chat_responder=_novelty_fail_chat)
    try:
        cfg = _cfg(
            tmp_path,
            base_url=state["base_url"],
            wiki_root=tmp_path / "wiki",
            corpus_root=tmp_path / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        wiki_root = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "apollo.md").write_text("# Apollo\nApollo lunar moon record.\n", encoding="utf-8")
        for i in range(6):
            (cfg.corpus_root / f"bg_{i}.md").write_text(
                f"# Apollo Bg {i}\nApollo lunar moon archive {i}.\n", encoding="utf-8"
            )
        (cfg.corpus_root / "cryo.md").write_text("# Cryo\nCryo helium superfluid reserve.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                apollo_cid = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "apollo.md")
                cryo_cid = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "cryo.md")
                await arecall_payload(rt, "Apollo lunar moon", top_k=1, allow_scout=True)
                await aread_chunk_payload(rt, cryo_cid)
                with rt.state_lock:
                    assert any(cryo_cid in entry[2] for entry in rt.nav_harvested)
                assert await wait_for_scout_idle(rt, timeout=20.0)
                # Novelty gate drops cards repeating only top-5 chunk_id=[apollo_cid]
                assert not (wiki_root / "no-novelty.md").exists()
                assert apollo_cid != cryo_cid

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_gate7_aheal_stale_wiki_bounds_and_tier0_skip(tmp_path: Path) -> None:
    def _heal_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert cids
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "healed-card",
                        "pref_label": "Healed Card",
                        "alt_labels": "none",
                        "related_titles": "none",
                        "kind": "concept",
                        "body": f"Healed [chunk_id={cids[0]}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_heal_chat)
    try:
        cfg = _cfg(
            tmp_path / "heal",
            base_url=state["base_url"],
            wiki_root=tmp_path / "heal" / "wiki",
            corpus_root=tmp_path / "heal" / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        sa = cfg.corpus_root / "sa.md"
        sb = cfg.corpus_root / "sb.md"
        sc = cfg.corpus_root / "sc.md"
        sa.write_text("# Src A\nGlacier fjord initial A.\n", encoding="utf-8")
        sb.write_text("# Src B\nCobalt rover initial B.\n", encoding="utf-8")
        sc.write_text("# Src C\nQuartz turbine reserve C.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid_a = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sa.md")
                cid_b = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sb.md")
                cid_c = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sc.md")
                await write_wiki_and_sync(
                    rt,
                    slug="heal-a",
                    title="Heal Card A",
                    body=f"A [chunk_id={cid_a}] [chunk_id={cid_c}].",
                    source_chunk_ids=[cid_a, cid_c],
                    wait_for_sync=True,
                )
                await write_wiki_and_sync(
                    rt,
                    slug="heal-b",
                    title="Heal Card B",
                    body=f"B [chunk_id={cid_b}] [chunk_id={cid_c}].",
                    source_chunk_ids=[cid_b, cid_c],
                    wait_for_sync=True,
                )
                gen = rt.index_generation
                sa.write_text("# Src A\nGlacier fjord updated much longer text A.\n", encoding="utf-8")
                deadline = time.monotonic() + 15.0
                while rt.index_generation <= gen and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                assert rt.index_generation > gen, f"last_error={rt.last_error}"
                gen_b = rt.index_generation
                sb.write_text("# Src B\nCobalt rover updated much longer text B.\n", encoding="utf-8")
                deadline = time.monotonic() + 15.0
                while rt.index_generation <= gen_b and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                assert rt.index_generation > gen_b, f"last_error={rt.last_error}"
                res1 = await yaw_runtime.aheal_stale_wiki(rt, max_cards=1)
                assert len(res1["queued"]) == 1 and len(res1["skipped"]) == 1 and res1["ok"] is False
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert not lint_wiki(cfg).ok
                res2 = await yaw_runtime.aheal_stale_wiki(rt, max_cards=5)
                assert len(res2["queued"]) == 1 and res2["skipped"] == []
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert lint_wiki(cfg).ok

            # Tier-0 (qa_model="", lm=None) places stale cards in skipped cleanly
            cfg_t0 = _cfg(
                tmp_path / "t0", qa_model="", wiki_root=tmp_path / "t0" / "wiki", corpus_root=tmp_path / "t0" / "corpus"
            )
            assert cfg_t0.corpus_root is not None
            cfg_t0.corpus_root.mkdir(parents=True)
            s0 = cfg_t0.corpus_root / "s0.md"
            s0.write_text("# S0\nGlacier note.\n", encoding="utf-8")
            async with runtime_lifespan(cfg_t0, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt0:
                idx0 = get_retrieval_index(rt0)
                c0 = int(idx0.chunk_ids[0])
                await write_wiki_and_sync(
                    rt0,
                    slug="stale-t0",
                    title="Stale T0",
                    body=f"T0 [chunk_id={c0}].",
                    source_chunk_ids=[c0],
                    wait_for_sync=True,
                )
                gen0 = rt0.index_generation
                s0.write_text("# S0\nGlacier edited.\n", encoding="utf-8")
                deadline = time.monotonic() + 15.0
                while rt0.index_generation <= gen0 and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                res_t0 = await yaw_runtime.aheal_stale_wiki(rt0, max_cards=5)
                assert res_t0["queued"] == [] and res_t0["skipped"] == ["stale-t0.md"] and res_t0["ok"] is False

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_off_loop_enqueue_scout_query_and_harvest_navigation_thread_safety(tmp_path: Path) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = _cfg(
            tmp_path / "thread_scout",
            base_url=state["base_url"],
            wiki_root=tmp_path / "thread_scout" / "wiki",
            corpus_root=tmp_path / "thread_scout" / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "a.md").write_text("# Doc A\nApollo lunar booster valve.\n", encoding="utf-8")
        (cfg.corpus_root / "b.md").write_text("# Doc B\nCryo helium superfluid stage.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(
                cfg,
                live=True,
                wait_for_ready=True,
                embed_fn=topic_embed,
                lm=None,
                enable_scout=False,
            ) as rt:
                # Attach bounded scout_queue without starting a background consumer to observe items directly.
                rt.scout_queue = asyncio.Queue(maxsize=2)
                idx = get_retrieval_index(rt)
                assert idx.size == 2
                db_path, corpus_root, _ = rt_state.resolve_rt_paths(rt)
                conn = rt_state.get_ro_conn(rt, db_path)
                p_all = hydrate_chunk_ids(
                    idx, [(int(idx.chunk_ids[0]), 1.0), (int(idx.chunk_ids[1]), 0.9)], corpus_root, conn=conn
                )
                assert len(p_all) == 2
                gen = rt.index_generation

                # Record a recall with top5=[p_all[0]], then harvest p_all[1] from a background thread.
                rt_queries._record_recall_for_harvest(rt, idx, "off loop harvest query", None, (p_all[0],), (), gen)

                results: dict[str, Any] = {}

                def _worker() -> None:
                    rt_queries._harvest_navigation(rt, (p_all[1],), allow_scout=True)
                    results["direct_ok"] = rt_queries._enqueue_scout_query(
                        rt, "second off loop query", (p_all[0],), (), gen
                    )
                    # Queue is maxsize=2; third item must trigger QueueFull on loop and discard seen reservation.
                    results["full_scheduled"] = rt_queries._enqueue_scout_query(
                        rt, "overflow off loop query", (p_all[0],), (), gen
                    )

                t = threading.Thread(target=_worker)
                t.start()
                t.join(timeout=5.0)
                assert not t.is_alive()
                assert results["direct_ok"] is True
                assert results["full_scheduled"] is True

                # Yield to the event loop so call_soon_threadsafe callbacks execute on rt.async_loop.
                await asyncio.sleep(0)
                await asyncio.sleep(0)

                items: list[rt_state.ScoutQueueItem] = []
                while not rt.scout_queue.empty():
                    items.append(rt.scout_queue.get_nowait())
                assert [it[0] for it in items] == ["off loop harvest query", "second off loop query"]
                with rt.state_lock:
                    assert "overflow off loop query" not in rt.scout_seen_queries

                # After draining queue, the overflow query can now be re-enqueued cleanly.
                def _retry_worker() -> None:
                    results["retry_ok"] = rt_queries._enqueue_scout_query(
                        rt, "overflow off loop query", (p_all[0],), (), gen
                    )

                t2 = threading.Thread(target=_retry_worker)
                t2.start()
                t2.join(timeout=5.0)
                assert results["retry_ok"] is True
                await asyncio.sleep(0)
                assert rt.scout_queue.get_nowait()[0] == "overflow off loop query"

                # Closed loop handles RuntimeError cleanly and rolls back seen reservation.
                closed_loop = asyncio.new_event_loop()
                closed_loop.close()
                saved_loop = rt.async_loop
                rt.async_loop = closed_loop
                try:
                    assert rt_queries._enqueue_scout_query(rt, "closed loop query", (p_all[0],), (), gen) is False
                    with rt.state_lock:
                        assert "closed loop query" not in rt.scout_seen_queries
                finally:
                    rt.async_loop = saved_loop

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_fast_recall_leaves_harvest_and_scout_queue_untouched(tmp_path: Path) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = _cfg(
            tmp_path,
            base_url=state["base_url"],
            wiki_root=tmp_path / "wiki",
            corpus_root=tmp_path / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha.md").write_text("# Alpha\nCryo valve telemetry record.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(
                cfg,
                live=False,
                wait_for_ready=True,
                embed_fn=topic_embed,
                lm=None,
                enable_scout=False,
            ) as rt:
                rt.scout_queue = asyncio.Queue(maxsize=8)
                payload = await arecall_payload(rt, "unrelated hook probe", top_k=2, allow_scout=True, fast=True)
                assert payload["results"]
                assert payload.get("card_queued") is not True
                with rt.state_lock:
                    assert len(rt.nav_recent_recalls) == 0
                    assert rt.scout_queue.empty()

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_record_recall_for_harvest_island_deduped_top5_prevents_false_harvest(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, corpus_root=tmp_path / "corpus", chunk_size=60, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    # Build one multi-chunk AST section (5 chunks sharing an AST island) and one separate document.
    (cfg.corpus_root / "island.py").write_text(
        "def big_fn():\n" + "".join(f"    val_{i} = 'apollo orbital telemetry {i}'\n" for i in range(18)),
        encoding="utf-8",
    )
    (cfg.corpus_root / "other.md").write_text("# Other\nCryo xenon reserve note.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            island_pos = [p for p in range(idx.size) if idx.rel_path_at(p) == "island.py"]
            other_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "other.md")
            assert len(island_pos) >= 5
            db_path, corpus_root, _ = rt_state.resolve_rt_paths(rt)
            conn = rt_state.get_ro_conn(rt, db_path)
            island_cids = [int(idx.chunk_ids[p]) for p in island_pos[:5]]
            other_cid = int(idx.chunk_ids[other_pos])
            # res.ranked[:5] contains only island chunks; after island dedup rank 2 is other_cid.
            ranked = tuple((cid, 1.0 - 0.05 * i) for i, cid in enumerate((*island_cids, other_cid)))
            sr = SearchResult(
                ranked=ranked, log_bf=2.0, max_chunk_score=1.0, top1_cosine=0.8, d_eff=8.0, n_candidates=6
            )
            p_top2 = hydrate_chunk_ids(idx, [(island_cids[0], 1.0), (other_cid, 0.75)], corpus_root, conn=conn)
            assert len(p_top2) == 2
            gen = rt.index_generation
            rt_queries._record_recall_for_harvest(rt, idx, "island dedup probe", sr, p_top2, (), gen)
            with rt.state_lock:
                _, top5_cids, _, _, _ = rt.nav_recent_recalls["default"][-1]
            assert other_cid in top5_cids
            rt_queries._harvest_navigation(rt, (p_top2[1],), allow_scout=True)
            with rt.state_lock:
                assert len(rt.nav_harvested) == 0

    asyncio.run(_run())


def test_heal_card_marked_stale_pins_drifted_slug_and_handles_reserved_prefix_h1(tmp_path: Path) -> None:
    def _heal_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert cids
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "drifted-duplicate-slug",
                        "pref_label": "Apollo Alpha Healed",
                        "alt_labels": "none",
                        "related_titles": "Src Alpha",
                        "kind": "concept",
                        "body": f"Healed card body citing [chunk_id={cids[0]}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_heal_chat)
    try:
        cfg = _cfg(
            tmp_path / "heal_marked",
            base_url=state["base_url"],
            wiki_root=tmp_path / "heal_marked" / "wiki",
            corpus_root=tmp_path / "heal_marked" / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        wiki_root = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "src_a.md").write_text(
            "# Src Alpha\nGlacier fjord orbital booster note.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid_a = int(idx.chunk_ids[0])
                await write_wiki_and_sync(
                    rt,
                    slug="original-card",
                    title="task: question answering | query: Alpha Card",
                    body=f"Initial body [chunk_id={cid_a}].",
                    source_chunk_ids=[cid_a],
                    wait_for_sync=True,
                )
                orig_path = wiki_root / "original-card.md"
                raw_text = orig_path.read_text(encoding="utf-8")
                marked_text = raw_text.replace("stale: false", "stale: true", 1)
                assert "stale: true" in marked_text
                orig_path.write_text(marked_text, encoding="utf-8")
                assert not lint_wiki(cfg).ok

                res = await yaw_runtime.aheal_stale_wiki(rt, max_cards=5)
                assert res["queued"] == ["original-card.md"]
                assert res["skipped"] == []
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert lint_wiki(cfg).ok
                assert not (wiki_root / "drifted-duplicate-slug.md").exists()
                healed_text = orig_path.read_text(encoding="utf-8")
                assert "stale: true" not in healed_text
                assert "# Apollo Alpha Healed" in healed_text

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_session_scoped_harvest_isolation_and_enriched_enqueue(tmp_path: Path) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = _cfg(tmp_path / "sess_iso", base_url=state["base_url"], wiki_root=tmp_path / "sess_iso" / "wiki")
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "a.md").write_text("# Doc A\nApollo thruster primary.\n", encoding="utf-8")
        for i in range(4):
            (cfg.corpus_root / f"apollo_{i}.md").write_text(
                f"# Apollo {i}\nApollo orbital thruster subsystem {i}.\n", encoding="utf-8"
            )
        (cfg.corpus_root / "b.md").write_text("# Doc B\nCryo xenon buffer archive.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid_b = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "b.md")])
                rt.scout_queue = asyncio.Queue(maxsize=8)
                rt.async_loop = asyncio.get_running_loop()

                await arecall_payload(rt, "apollo thruster", top_k=1, allow_scout=True, session_key="sess-a")
                await arecall_payload(rt, "cryo archive", top_k=1, allow_scout=True, session_key="sess-b")
                assert rt.scout_queue.qsize() == 2

                # sess-a reads cid_b -> must correlate with sess-a's recall and STILL enqueue enriched tail
                await rt_queries.aread_chunk_payload(rt, cid_b, session_key="sess-a")
                await asyncio.sleep(0)
                assert rt.scout_queue.qsize() == 3
                assert rt.nav_harvested[-1][0] == "apollo thruster"
                assert cid_b in rt.nav_harvested[-1][2]

                # Repeating the identical harvest deduplicates cleanly via nav_seen_harvests
                await rt_queries.aread_chunk_payload(rt, cid_b, session_key="sess-a")
                await asyncio.sleep(0)
                assert rt.scout_queue.qsize() == 3

                drained = [rt.scout_queue.get_nowait() for _ in range(3)]
                assert drained[0][0] == "apollo thruster"
                assert drained[1][0] == "cryo archive"
                assert drained[2][0] == "apollo thruster"
                assert cid_b in {cid for cid, _ in drained[2][2]}

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_duplicate_h1_heal_cards_and_recall_do_not_collide_or_hijack(tmp_path: Path, monkeypatch: Any) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = _cfg(tmp_path / "dup_h1", base_url=state["base_url"], wiki_root=tmp_path / "dup_h1" / "wiki")
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "src1.md").write_text("# Source One\nIon valve primary telemetry.\n", encoding="utf-8")
        (cfg.corpus_root / "src2.md").write_text("# Source Two\nSolar vane backup telemetry.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid1 = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "src1.md")])
                cid2 = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "src2.md")])
                db_path, corpus_root, wiki_root = rt_state.resolve_rt_paths(rt)
                assert wiki_root is not None

                await write_wiki_and_sync(
                    rt, slug="card-one", title="Shared H1", body=f"One [chunk_id={cid1}].", source_chunk_ids=[cid1]
                )
                await write_wiki_and_sync(
                    rt, slug="card-two", title="Shared H1", body=f"Two [chunk_id={cid2}].", source_chunk_ids=[cid2]
                )
                p_one = wiki_root / "card-one.md"
                p_two = wiki_root / "card-two.md"
                p_one.write_text(
                    p_one.read_text(encoding="utf-8").replace("stale: false", "stale: true", 1), encoding="utf-8"
                )
                p_two.write_text(
                    p_two.read_text(encoding="utf-8").replace("stale: false", "stale: true", 1), encoding="utf-8"
                )

                conn = rt_state.get_ro_conn(rt, db_path)
                q_vec = np.asarray(topic_embed(["Shared H1"])[0], dtype=np.float32)
                item1 = rt_scout._build_heal_item_sync(
                    rt,
                    idx,
                    rt.index_generation,
                    db_path,
                    corpus_root,
                    wiki_root,
                    None,
                    "card-one.md",
                    "Shared H1",
                    ("src1.md",),
                    q_vec,
                )
                item2 = rt_scout._build_heal_item_sync(
                    rt,
                    idx,
                    rt.index_generation,
                    db_path,
                    corpus_root,
                    wiki_root,
                    None,
                    "card-two.md",
                    "Shared H1",
                    ("src2.md",),
                    q_vec,
                )
                assert item1 is not None and item1[4] == "card-one.md"
                assert item2 is not None and item2[4] == "card-two.md"

                # Regular recall with matching query "Shared H1" has heal_target_rel=None and cannot hijack heal targets
                hp1 = hydrate_chunk_ids(idx, [(cid1, 1.0)], corpus_root, conn=conn)
                regular_item: yaw_runtime.ScoutQueueItem = ("Shared H1", hp1, (), rt.index_generation, None)
                seen_pass1: list[Any] = []

                def _fake_scout(
                    _q: str,
                    _top: Any,
                    _lm: Any,
                    *,
                    pass1_top5_ids: Any = None,
                    **_kw: Any,
                ) -> tuple[str, str, str, str, tuple[int, ...]]:
                    seen_pass1.append(pass1_top5_ids)
                    return ("drifted-slug", "Healed H1", f"Healed [chunk_id={cid2}].", "concept", (cid2,))

                async def _allow_cf(*_a: Any, **_kw: Any) -> bool:
                    return True

                monkeypatch.setattr(rt_scout, "synthesize_scout_card", _fake_scout)
                monkeypatch.setattr(rt_scout, "_passes_counterfactual_rerank", _allow_cf)
                rt.lifecycle = "ready"
                assert rt.lm is not None

                await rt_scout.process_scout_item(rt, regular_item, rt.lm)
                await rt_scout.process_scout_item(rt, item1, rt.lm)
                await rt_scout.process_scout_item(rt, item2, rt.lm)

                # Regular recall kept novelty gate while both heal items pinned their exact files
                assert seen_pass1[0] == frozenset({cid1})
                assert seen_pass1[1] is None and seen_pass1[2] is None
                assert "stale: false" in p_one.read_text(encoding="utf-8")
                assert "stale: false" in p_two.read_text(encoding="utf-8")
                assert (wiki_root / "drifted-slug.md").is_file()

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
