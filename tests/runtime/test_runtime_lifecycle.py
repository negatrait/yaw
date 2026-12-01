"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import os
import re
import sqlite3
import stat
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import dspy
import fastmcp
import filelock
import numpy as np
import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from numpy.typing import NDArray

import yaw.runtime as yaw_runtime
import yaw.runtime.harvest as rt_harvest
import yaw.runtime.state as rt_state
import yaw.runtime.status as rt_status
from tests.runtime.runtime_helpers import (
    _cfg,
)
from tests.wire_replay import make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawConfig, YawRuntimeError, redact_secrets, require_path
from yaw.qa import aask_runtime, build_qa_agent
from yaw.retrieval import (
    build_retrieval_index,
    dump_recall_json,
    format_recall_text,
    open_readonly_db,
)
from yaw.runtime import (
    YawRuntime,
    acquire_daemon_control,
    aread_chunk_payload,
    arecall_payload,
    control_token_path,
    get_retrieval_index,
    get_status,
    read_db_chunk_count,
    reload_retrieval_index,
    resolve_program_path,
    runtime_lifespan,
    snapshot_status,
    sync_embed_concurrency_limit,
    wait_ready_async,
)
from yaw.wiki import create_lm


def test_fastmcp_gate_and_runtime_module_isolation(tmp_path: Path) -> None:
    assert fastmcp.__version__
    mcp = FastMCP("yaw")
    app = mcp.http_app(path="/mcp")
    assert callable(app)
    assert ToolError is not None and ToolAnnotations is not None

    rt_dir = Path(__file__).resolve().parents[2] / "yaw" / "runtime"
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

    assert not hasattr(yaw_runtime, "recall")
    assert callable(yaw_runtime.run_session_hook)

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


def _seed_booster_corpus(corpus_root: Path) -> None:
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


async def _wait_next_gen(rt: YawRuntime, prev_gen: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and rt.index_generation == prev_gen:
        await asyncio.sleep(0.05)
    assert rt.index_generation == prev_gen + 1


def test_live_reactive_swap_maxp_idle_noop_and_generation_bumps(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root
    _seed_booster_corpus(corpus_root)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=False, embed_fn=topic_embed, lm=create_lm(cfg)
        ) as rt:
            assert isinstance(rt, YawRuntime)
            assert await wait_ready_async(rt, timeout=20.0) is True
            assert await wait_ready_async(rt, timeout=None) is True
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

            (corpus_root / "empty.md").write_text("  \n", encoding="utf-8")
            (corpus_root / "ignored.bin").write_bytes(b"\x01\x02")
            await asyncio.sleep(0.2)
            assert rt.index_generation == gen0

            live_file = corpus_root / "live_new.md"
            live_file.write_text(
                "# XylophoneZither Bio\nNeil Armstrong played XylophoneZither in Ohio.\n", encoding="utf-8"
            )
            await _wait_next_gen(rt, gen0)
            res = (await arecall_payload(rt, "XylophoneZither", top_k=3))["results"]
            assert any(h["source"]["rel_posix_path"] == "live_new.md" for h in res)
            assert get_status(rt).num_chunks > idx0.size
            assert get_retrieval_index(rt).size == get_status(rt).num_chunks

            gen1 = rt.index_generation
            live_file.write_text("# XylophoneZither Bio\nNeil Armstrong mastered XylophoneZither.\n", encoding="utf-8")
            await _wait_next_gen(rt, gen1)

            gen2 = rt.index_generation
            live_file.unlink()
            await _wait_next_gen(rt, gen2)

    asyncio.run(_run())


def test_live_unlocked_embed_inference_and_no_thread_leaks(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None
    _seed_booster_corpus(cfg.corpus_root)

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
            assert await wait_ready_async(rt, timeout=20.0) is True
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


def test_bounded_semaphore_busy_admission(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, queue_maxsize=2, api_key="super-secret-xyz987")
    assert cfg.corpus_root is not None and cfg.db_path is not None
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

    async def _verify_busy() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=slow_embed, lm=None) as rt:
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

    try:
        asyncio.run(_verify_busy())
    finally:
        release_all.set()


def test_compiled_program_resolution_and_aask_runtime_precedence(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, api_key="super-secret-xyz987")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc.md").write_text(
        "# Xylophone Fact\nNeil Armstrong played the XylophoneZither in Ohio.\n",
        encoding="utf-8",
    )

    def chat_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply(
                "Search", [{"name": "search_passages", "args": {"query": "XylophoneZither", "top_k": 1}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        return (
            200,
            tool_reply("Submit", [{"name": "submit", "args": {"answer": f"XylophoneZither [chunk_id={cids[0]}]"}}]),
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

        async def _verify_programs() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:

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
                assert qa_res_no_fallback.answer.startswith("XylophoneZither")
                assert "CUSTOM_OPT_INSTR_MARKER" not in json.dumps(seen_reqs[-1]["messages"])

                assert cfg.compiled_program_path is not None
                comp_agent = build_qa_agent([_dummy_tool], max_iters=cfg.react_max_iters)
                assert comp_agent.react.signature is not None
                comp_agent.react.signature = comp_agent.react.signature.with_instructions("CUSTOM_COMPILED_MARKER")
                comp_agent.save(str(cfg.compiled_program_path), save_program=False)
                assert resolve_program_path(cfg) == cfg.compiled_program_path

                qa_res_comp = await aask_runtime(rt, "What instrument?")
                assert qa_res_comp.answer.startswith("XylophoneZither")
                assert "CUSTOM_COMPILED_MARKER" in json.dumps(seen_reqs[-1]["messages"])

        asyncio.run(_verify_programs())


def test_get_status_secret_redaction_and_embed_concurrency_cap(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, api_key="super-secret-xyz987")
    assert cfg.corpus_root is not None and cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc.md").write_text("# Doc\nSecret redaction corpus entry.\n", encoding="utf-8")

    async def _verify_redaction() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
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

            expected_cap = max(1, min(32, min(32, rt_state._available_cpu_count() + 4) - 4))
            assert sync_embed_concurrency_limit(32) == expected_cap

    asyncio.run(_verify_redaction())


def test_acquire_daemon_control_lock_token_permissions_and_reuse(tmp_path: Path) -> None:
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
                embed_fn=topic_embed,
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
            if pending := tuple(rt.status_tasks):
                await asyncio.gather(*pending)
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
            if pending := tuple(rt.status_tasks):
                await asyncio.gather(*pending)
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
                if pending := tuple(rt.status_tasks):
                    await asyncio.gather(*pending)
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

    corpus_root, status_path = cfg.corpus_root, cfg.status_path

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=post_ready_failing_embed, lm=None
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
            if pending := tuple(rt.status_tasks):
                await asyncio.gather(*pending)
            disk_text = status_path.read_text(encoding="utf-8")
            assert '"lifecycle": "error"' in disk_text
            assert secret_tok not in disk_text

    asyncio.run(_run())


def test_runtime_lifespan_catchup_failure_and_bad_config_release_lock(tmp_path: Path) -> None:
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


def test_empty_db_missing_chunks_table_reads_zero_index(tmp_path: Path) -> None:
    cfg_notbl = _cfg(tmp_path / "no_chunks_tbl")
    assert cfg_notbl.corpus_root is not None and cfg_notbl.db_path is not None
    cfg_notbl.corpus_root.mkdir(parents=True)
    cfg_notbl.db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(cfg_notbl.db_path)):
        pass
    assert read_db_chunk_count(cfg_notbl.db_path) == 0
    with contextlib.closing(open_readonly_db(cfg_notbl.db_path)) as empty_ro:
        assert build_retrieval_index(empty_ro).size == 0


def test_wait_ready_async_catchup_stop_and_status_oserror(tmp_path: Path) -> None:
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


def test_live_wait_ready_timeout_error_and_external_evt_not_ready(tmp_path: Path) -> None:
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
            if pending := tuple(rt.status_tasks):
                await asyncio.gather(*pending)
            assert rt.config.status_path is not None
            disk_status = json.loads(rt.config.status_path.read_text(encoding="utf-8"))
            assert disk_status["lifecycle"] == "error"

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


def test_ensure_ready_persists_status_once_per_error_and_async_sparse_harvests_on_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "err_dedup", wiki_root=tmp_path / "err_dedup" / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Doc A\nApollo orbital thruster.\n", encoding="utf-8")
    for i in range(5):
        (cfg.corpus_root / f"apollo_{i}.md").write_text(
            f"# Apollo {i}\nApollo orbital thruster subsystem {i}.\n", encoding="utf-8"
        )
    (cfg.corpus_root / "b.md").write_text("# Doc B\nCryo xenon buffer archive.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            # 1. aread_chunk_payload harvests directly on event loop without call_soon_threadsafe
            idx = get_retrieval_index(rt)
            cid_b = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "b.md")])
            rt.scout_queue = asyncio.Queue(maxsize=4)
            await arecall_payload(rt, "apollo thruster", top_k=1, allow_scout=True, session_key="s1")
            assert rt.scout_queue.qsize() == 1
            loop = asyncio.get_running_loop()
            orig_cst = loop.call_soon_threadsafe

            def _guard_scout_cst(callback: Any, *args: Any, **kwargs: Any) -> Any:
                if callback is rt_harvest._put_scout_item_on_loop:
                    raise AssertionError("aread_chunk_payload must harvest on event loop, not via call_soon_threadsafe")
                return orig_cst(callback, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(loop, "call_soon_threadsafe", _guard_scout_cst)
                await aread_chunk_payload(rt, cid_b, session_key="s1")
            assert rt.scout_queue.qsize() == 2

            # 2. Repeated ensure_ready() on mutated rt.pipeline.error persists status.json once without task churn
            get_status_calls = 0
            orig_get_status = rt_status.get_status

            def _counting_get_status(active_rt: YawRuntime) -> Any:
                nonlocal get_status_calls
                get_status_calls += 1
                return orig_get_status(active_rt)

            monkeypatch.setattr(rt_status, "get_status", _counting_get_status)
            rt.pipeline.error = RuntimeError("direct-mutated-pipeline-error")
            for _ in range(5):
                with pytest.raises(YawRuntimeError) as exc_nr:
                    rt_status.ensure_ready(rt)
                assert exc_nr.value.code == "NOT_READY"
            pending = tuple(rt.status_tasks)
            if pending:
                await asyncio.gather(*pending)
            assert get_status_calls == 1
            assert cfg.status_path is not None
            assert '"lifecycle": "error"' in cfg.status_path.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_persist_status_off_loop_retries_oserror_and_flushes_concurrent_second_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "status_dirty")
    assert cfg.corpus_root is not None and cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Doc\nStatus dirty check.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            # 1. Transient OSError during get_status must NOT mark error_status_persisted=True
            orig_write = rt_status.write_text_atomic
            fail_once = [True]

            def _flaky_write(path: Path, content: str) -> None:
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("disk full transient")
                orig_write(path, content)

            with monkeypatch.context() as mp:
                mp.setattr(rt_status, "write_text_atomic", _flaky_write)
                rt_status.record_runtime_error(rt, RuntimeError("first-boom"))
                rt_status.persist_status_off_loop(rt)
                await asyncio.gather(*tuple(rt.status_tasks))
                assert rt.error_status_persisted is False

            rt_status.persist_status_off_loop(rt)
            await asyncio.gather(*tuple(rt.status_tasks))
            assert rt.error_status_persisted is True
            assert cfg.status_path is not None
            assert "first-boom" in cfg.status_path.read_text(encoding="utf-8")

            # 2. Second error arriving mid-flight while status write is running must still flush to disk
            entered_write = threading.Event()
            release_write = threading.Event()
            orig_get_status = rt_status.get_status

            def _gated_get_status(active_rt: YawRuntime) -> Any:
                if not entered_write.is_set():
                    entered_write.set()
                    assert release_write.wait(timeout=5.0)
                return orig_get_status(active_rt)

            with monkeypatch.context() as mp:
                mp.setattr(rt_status, "get_status", _gated_get_status)
                rt_status.record_runtime_error(rt, RuntimeError("midflight-first"))
                rt_status.persist_status_off_loop(rt)
                assert await asyncio.to_thread(entered_write.wait, 5.0)
                rt_status.record_runtime_error(rt, RuntimeError("midflight-second"))
                rt_status.persist_status_off_loop(rt)
                release_write.set()
                await asyncio.gather(*tuple(rt.status_tasks))
            assert "midflight-second" in cfg.status_path.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_discard_status_task_reflushes_dirty_set_between_pop_and_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path / "dirty_gap")
    assert cfg.corpus_root is not None and cfg.status_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Doc\nStatus dirty gap check.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            orig_pop = rt_status._pop_status_dirty
            injected_late = False

            def _pop_then_dirty(active_rt: YawRuntime) -> bool:
                nonlocal injected_late
                was_dirty = orig_pop(active_rt)
                if not was_dirty and not injected_late:
                    injected_late = True
                    # Simulate a late error arriving after _pop_status_dirty returned False
                    # but before _discard_status_task discards the finishing task.
                    rt_status.record_runtime_error(active_rt, RuntimeError("gap-late-error"))
                    rt_status.persist_status_off_loop(active_rt)
                return was_dirty

            monkeypatch.setattr(rt_status, "_pop_status_dirty", _pop_then_dirty)
            rt_status.record_runtime_error(rt, RuntimeError("gap-initial-error"))
            rt_status.persist_status_off_loop(rt)
            while rt.status_tasks:
                await asyncio.gather(*tuple(rt.status_tasks))
            assert injected_late is True
            assert cfg.status_path is not None
            assert "gap-late-error" in cfg.status_path.read_text(encoding="utf-8")

    asyncio.run(_run())
