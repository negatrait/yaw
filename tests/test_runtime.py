"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
import os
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
from tests.wire_replay import DEFAULT_TOPICS, make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import HydratedPassage, YawConfig, YawRuntimeError
from yaw.pipeline import DspyBatchEmbedder
from yaw.qa import build_qa_agent
from yaw.retrieval import build_retrieval_index, open_readonly_db
from yaw.runtime import (
    YawRuntime,
    aask,
    acquire_daemon_control,
    aexpand_neighbors_payload,
    aread_chunk_payload,
    arecall,
    arecall_payload,
    ask,
    ask_once,
    build_recall_payload,
    close_runtime,
    control_token_path,
    create_lm,
    dump_recall_json,
    format_recall_text,
    get_retrieval_index,
    get_status,
    lint_workspace,
    list_wiki_entries,
    read_db_chunk_count,
    read_wiki_entry,
    recall,
    recall_once,
    recall_once_payload,
    redact_secrets,
    reload_retrieval_index,
    require_path,
    resolve_program_path,
    runtime_lifespan,
    snapshot_status,
    start_runtime,
    sync_embed_concurrency_limit,
    wait_ready,
    wait_ready_async,
    write_wiki_and_sync,
)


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

    rt_path = Path(__file__).resolve().parent.parent / "yaw" / "runtime.py"
    src = rt_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(rt_path))
    class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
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

    with pytest.raises(YawRuntimeError) as exc_live:
        start_runtime(cfg, live=True, wait_for_ready=False, embed_fn=tracked_embed, lm=create_lm(cfg))
    assert exc_live.value.code == "INVALID_INPUT"

    rt = start_runtime(
        cfg,
        live=False,
        wait_for_ready=True,
        embed_fn=tracked_embed,
        lm=create_lm(cfg),
    )
    try:
        # Second runtime on same workspace lock_path must fail immediately with BUSY
        with pytest.raises(YawRuntimeError) as exc_lock:
            start_runtime(cfg, live=False, wait_for_ready=True, embed_fn=tracked_embed, lm=create_lm(cfg))
        assert exc_lock.value.code == "BUSY"

        st = get_status(rt)
        assert st.lifecycle == "ready"
        assert st.provider_ready is True
        assert st.num_chunks == 0
        assert st.pid == os.getpid()
        assert cfg.status_path.is_file()
        disk_st = json.loads(cfg.status_path.read_text(encoding="utf-8"))
        assert disk_st["lifecycle"] == "ready"
        assert disk_st["num_chunks"] == 0

        # Empty ready corpus: recall returns (), arecall_payload returns {"results": []}, ask raises EMPTY_INDEX
        probe_count = len(embed_calls)
        assert recall(rt, "anything", top_k=5) == ()
        assert asyncio.run(arecall_payload(rt, "anything", top_k=5)) == {"results": []}
        assert format_recall_text({"results": []}) == "No matching passages found."
        assert json.loads(dump_recall_json({"results": []})) == {"results": []}
        assert len(embed_calls) == probe_count
        with pytest.raises(YawRuntimeError) as exc_empty:
            ask(rt, "What happened?")
        assert exc_empty.value.code == "EMPTY_INDEX"

        # Validation precedence: INVALID_INPUT wins BEFORE NOT_READY and SHUTTING_DOWN
        rt.lifecycle = "starting"
        bad_queries: list[Any] = ["", "   ", 123]
        for bad_q in bad_queries:
            with pytest.raises(YawRuntimeError) as exc_inp:
                recall(rt, bad_q)
            assert exc_inp.value.code == "INVALID_INPUT"
        bad_top_ks: list[Any] = [True, False, 0, 21, "5", 5.0]
        for bad_k in bad_top_ks:
            with pytest.raises(YawRuntimeError) as exc_k:
                recall(rt, "valid", top_k=bad_k)
            assert exc_k.value.code == "INVALID_INPUT"
        with pytest.raises(YawRuntimeError) as exc_nr:
            recall(rt, "valid query")
        assert exc_nr.value.code == "NOT_READY"
        with pytest.raises(YawRuntimeError) as exc_nr_ask:
            ask(rt, "Valid question?")
        assert exc_nr_ask.value.code == "NOT_READY"
        rt.lifecycle = "ready"
    finally:
        close_runtime(rt)

    # Idempotent close_runtime on already-stopped runtime (also releases held lock if any)
    rt.file_lock.acquire(timeout=0)
    close_runtime(rt)
    assert not rt.file_lock.is_locked
    assert rt.lifecycle == "stopped"
    with pytest.raises(YawRuntimeError) as exc_inp_stopped:
        ask(rt, "   ")
    assert exc_inp_stopped.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError) as exc_sd:
        recall(rt, "valid query")
    assert exc_sd.value.code == "SHUTTING_DOWN"

    # Restarting after close_runtime acquires lock cleanly
    rt2 = start_runtime(cfg, live=False, wait_for_ready=True, embed_fn=tracked_embed, lm=create_lm(cfg))
    try:
        assert get_status(rt2).lifecycle == "ready"
    finally:
        close_runtime(rt2)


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

            hits = await arecall(rt, "orbital booster", top_k=2)
            paths = [h.pointer.rel_posix_path for h in hits]
            assert len(hits) == 2
            assert {"multi.json", "booster_backup.md"} == set(paths)
            assert len({hit.pointer.span_label for hit in hits}) == 2
            assert rt.index_generation == gen0

            long_query = "orbital booster " * 80
            assert len(long_query.encode("utf-8")) > 1024
            assert len(await arecall(rt, long_query, top_k=2)) == 2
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
            res = await arecall(rt, "XylophoneZither", top_k=3)
            assert any(h.pointer.rel_posix_path == "live_new.md" for h in res)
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
            task = asyncio.create_task(arecall(rt, "gateprobe", top_k=2))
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

    def chat_responder(_turn_idx: int, _payload: dict[str, Any]) -> tuple[int, str]:
        return (
            200,
            "<next_thought>Answer directly</next_thought>\n"
            '<tool_calls>{"tool_calls": [{"name": "submit", "args": {"answer": "XylophoneZither"}}]}</tool_calls>',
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
        rt = start_runtime(cfg, live=False, wait_for_ready=True, embed_fn=slow_embed, lm=lm)
        stack.callback(close_runtime, rt)
        stack.callback(release_all.set)

        # Saturate queue_maxsize=2 -> 3rd concurrent recall and ask fail immediately with BUSY
        hold_enabled.set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(recall, rt, "saturate one", top_k=1)
            f2 = pool.submit(recall, rt, "saturate two", top_k=1)
            assert two_inside.wait(timeout=5.0)

            with pytest.raises(YawRuntimeError) as exc_busy_rec:
                recall(rt, "third caller")
            assert exc_busy_rec.value.code == "BUSY"

            with pytest.raises(YawRuntimeError) as exc_busy_ask:
                ask(rt, "Third QA caller?")
            assert exc_busy_ask.value.code == "BUSY"

            release_all.set()
            _ = f1.result(timeout=5.0), f2.result(timeout=5.0)
        hold_enabled.clear()

        # Verify default queue_maxsize == 32 and program loading precedence
        assert YawConfig(workspace_root=tmp_path).queue_maxsize == 32
        with pytest.raises(YawRuntimeError) as exc_req:
            require_path(None, "db_path")
        assert exc_req.value.code == "INVALID_INPUT"
        assert require_path(cfg.db_path, "db_path") == cfg.db_path.resolve()
        assert resolve_program_path(cfg) is None

        recalled_for_ser = recall(rt, "Which valve controls booster separation?", top_k=1)
        assert len(recalled_for_ser) == 1
        slip_payload = build_recall_payload(recalled_for_ser)
        ser = slip_payload["results"][0]
        assert ser["rank"] == 1
        assert ser["chunk_id"] == int(recalled_for_ser[0].pointer.chunk_id)
        assert ser["content_hash"].startswith("sha256:")
        assert ser["source"]["start_line"] == int(recalled_for_ser[0].resolved_start_line)
        assert ser["source"]["end_line"] == int(recalled_for_ser[0].resolved_end_line)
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

        qa_res_no_fallback = ask(rt, "What instrument?")
        assert qa_res_no_fallback.answer == "XylophoneZither"
        assert "CUSTOM_OPT_INSTR_MARKER" not in json.dumps(seen_reqs[-1]["messages"])

        assert cfg.compiled_program_path is not None
        comp_agent = build_qa_agent([_dummy_tool], max_iters=cfg.react_max_iters)
        assert comp_agent.react.signature is not None
        comp_agent.react.signature = comp_agent.react.signature.with_instructions("CUSTOM_COMPILED_MARKER")
        comp_agent.save(str(cfg.compiled_program_path), save_program=False)
        assert resolve_program_path(cfg) == cfg.compiled_program_path

        qa_res_comp = ask(rt, "What instrument?")
        assert qa_res_comp.answer == "XylophoneZither"
        assert "CUSTOM_COMPILED_MARKER" in json.dumps(seen_reqs[-1]["messages"])

        # Secret redaction in get_status and persisted status.json
        raw_leak = (
            f"key={cfg.api_key} auth=Bearer tok_abc123 oai=sk-live987654321 "
            "url=http://user:secretpass@127.0.0.1:8888/v1"
        )
        assert "super-secret-xyz987" not in redact_secrets(raw_leak, cfg.api_key)
        rt.last_error = raw_leak
        redacted_st = get_status(rt)
        disk_text = cfg.status_path.read_text(encoding="utf-8")
        for leaked in ("super-secret-xyz987", "tok_abc123", "sk-live987654321", "secretpass"):
            assert redacted_st.last_error is not None and leaked not in redacted_st.last_error
            assert leaked not in disk_text

        # Verify headroom clamp calculation and acquire_daemon_control / owns_file_lock handoff
        expected_cap = max(1, min(32, min(32, (os.process_cpu_count() or 1) + 4) - 4))
        assert sync_embed_concurrency_limit(32) == expected_cap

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

        rt_owned = start_runtime(
            ctrl_cfg,
            live=False,
            wait_for_ready=True,
            embed_fn=slow_embed,
            lm=create_lm(ctrl_cfg),
            file_lock=held_lock,
        )
        assert rt_owned.owns_file_lock is False
        close_runtime(rt_owned)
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
                await arecall(rt, "anything")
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
                await arecall(rt, "anything")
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
                    await arecall(rt, "anything")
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

        with pytest.raises(YawRuntimeError) as exc_empty:
            recall_once(cfg, "QuasarPulse99", top_k=1)
        assert exc_empty.value.code == "EMPTY_INDEX"

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=rank_embed, lm=create_lm(cfg)
            ) as rt:
                idx0 = get_retrieval_index(rt)
                gen0 = rt.index_generation
                assert idx0.size >= 2 and gen0 >= 1

                assert recall_once(cfg, "QuasarPulse99", top_k=1)[0].pointer.rel_posix_path == "doc_lex.md"
                once_payload = recall_once_payload(cfg, "QuasarPulse99", top_k=1)
                assert once_payload["results"][0]["source"]["rel_posix_path"] == "doc_lex.md"
                assert isinstance(once_payload["log_bf"], float) and isinstance(once_payload["coverage"], float)
                assert "certainty: log_bf=" in format_recall_text(once_payload)
                qa_res = ask_once(cfg, "Which doc matches QuasarPulse99?")
                assert qa_res.passages[0].pointer.rel_posix_path == "doc_lex.md"

                with contextlib.closing(open_readonly_db(db_path)) as ro_conn:
                    _ = build_retrieval_index(
                        ro_conn,
                        expected_embedding_model=cfg.embedding_model,
                        expected_task_mode=cfg.embedding_task_mode,
                    )
                with pytest.raises(YawRuntimeError) as exc_mm:
                    recall_once(replace(cfg, embedding_model="mismatched-model"), "QuasarPulse99", top_k=1)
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
            assert await arecall(rt, "Apollo", top_k=1)

            (corpus_root / "boom_after.md").write_text(
                "# Trigger\nPOST_READY_EMBED_BOOM breaks live ingestion.\n",
                encoding="utf-8",
            )
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and rt.pipeline.error is None:
                await asyncio.sleep(0.05)
            assert rt.pipeline.error is not None

            with pytest.raises(YawRuntimeError) as exc_rec:
                await arecall(rt, "Apollo")
            assert exc_rec.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_ask:
                await aask(rt, "Who commanded Apollo 11?")
            assert exc_ask.value.code == "NOT_READY"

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
                    lambda _texts: pytest.fail("arecall must not call sync __call__ on DspyBatchEmbedder"),
                )
                hits = await arecall(rt, "orbital booster", top_k=1)
                assert len(hits) == 1
                payload = await arecall_payload(rt, "orbital booster", top_k=1)
                assert len(payload["results"]) == 1
                assert isinstance(payload["log_bf"], float) and isinstance(payload["coverage"], float)
                assert "certainty: log_bf=" in format_recall_text(payload)
                assert json.loads(dump_recall_json(payload)) == payload
                assert len(acall_calls) == 2

        asyncio.run(_run())
        assert aclose_calls == 1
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
                    lambda _texts: pytest.fail("arecall Keff must not call sync __call__ on DspyBatchEmbedder"),
                )
                hits = await arecall(rt, "orbital booster valve specification", top_k=3)
                assert len(hits) == 3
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
            assert lint_workspace(cfg)["ok"] is True

            with pytest.raises(YawRuntimeError) as exc_qa:
                await aask(rt, "Who?")
            assert exc_qa.value.code == "MODEL_ERROR"

    asyncio.run(_run())
    with pytest.raises(YawRuntimeError) as exc_once:
        ask_once(cfg, "Who?")
    assert exc_once.value.code == "MODEL_ERROR"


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

    rt_restart = start_runtime(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None)
    try:
        assert "wiki:reactive-card.md" in get_retrieval_index(rt_restart).doc_titles
    finally:
        close_runtime(rt_restart)


def test_background_scout_queue_with_and_without_slm(tmp_path: Path) -> None:
    chat_gate = threading.Event()

    def _scout_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, str]:
        chat_gate.wait(timeout=10.0)
        if "response_format" in req:
            content = json.dumps(
                {
                    "slug": "scout-bridge",
                    "title": "Scout Bridge",
                    "kind": "note",
                    "body": "Grounded Apollo telemetry synthesis note.",
                }
            )
        else:
            content = (
                "[[ ## slug ## ]]\nscout-bridge\n"
                "[[ ## title ## ]]\nScout Bridge\n"
                "[[ ## kind ## ]]\nnote\n"
                "[[ ## body ## ]]\nGrounded Apollo telemetry synthesis note.\n"
                "[[ ## completed ## ]]"
            )
        return 200, content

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

    def _mixed_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, str]:
        fields = {
            "slug": "mixed-scout-card",
            "title": "Mixed Scout Card",
            "kind": "note",
            "body": "Synthesized strictly from fresh source.",
        }
        if "response_format" in req:
            content = json.dumps(fields)
        elif "<slug>" in "\n".join(str(m.get("content", "")) for m in req.get("messages", [])):
            content = (
                f"<slug>{fields['slug']}</slug>\n"
                f"<title>{fields['title']}</title>\n"
                f"<kind>{fields['kind']}</kind>\n"
                f"<body>{fields['body']}</body>\n"
            )
        else:
            content = (
                f"[[ ## slug ## ]]\n{fields['slug']}\n"
                f"[[ ## title ## ]]\n{fields['title']}\n"
                f"[[ ## kind ## ]]\n{fields['kind']}\n"
                f"[[ ## body ## ]]\n{fields['body']}\n"
                "[[ ## completed ## ]]"
            )
        return 200, content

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

                # 2. Mixed fresh+stale passages: hold rt.lm_sem to verify scout serializes on rt.lm_sem,
                #    then verify persisted card cites ONLY fresh_file.
                assert rt.lm_sem.acquire(timeout=2.0)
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
                    rt.lm_sem.release()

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
                assert src_paths == ["doc_fresh.md"]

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


def test_scout_error_handling_narrows_to_recoverable_and_propagates_bugs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = replace(
        _cfg(tmp_path / "scout_errors"),
        base_url="http://127.0.0.1:1/v1",
        wiki_root=tmp_path / "scout_errors" / "wiki",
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
    recoverable = iter(
        [
            YawRuntimeError("MODEL_ERROR", "transient scout failure"),
            DSPyError("malformed dspy output"),
        ]
    )

    def _raise_recoverable(*_args: Any, **_kwargs: Any) -> tuple[str, str, str, str] | None:
        raise next(recoverable)

    monkeypatch.setattr(yaw_runtime, "synthesize_scout_card", _raise_recoverable)
    runtime_logger = logging.getLogger("yaw.runtime")
    runtime_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="yaw.runtime")
    try:

        async def _run_recoverable() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                assert rt.scout_queue is not None
                for _ in range(2):
                    payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                    assert payload["card_queued"] is True
                await asyncio.wait_for(rt.scout_queue.join(), timeout=5.0)
                assert rt.lifecycle == "ready"
                assert rt.last_error is None

        asyncio.run(_run_recoverable())
        warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
        assert any("YawRuntimeError: [MODEL_ERROR] transient scout failure" in msg for msg in warnings)
        assert any("DSPyError: malformed dspy output" in msg for msg in warnings)

        caplog.clear()

        def _raise_type_error(*_args: Any, **_kwargs: Any) -> tuple[str, str, str, str] | None:
            raise TypeError("unexpected scout bug")

        monkeypatch.setattr(yaw_runtime, "synthesize_scout_card", _raise_type_error)

        async def _run_bug() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                assert rt.scout_queue is not None
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert payload["card_queued"] is True
                await asyncio.wait_for(rt.scout_queue.join(), timeout=5.0)
                assert rt.lifecycle == "error"
                assert rt.last_error is not None and "TypeError: unexpected scout bug" in rt.last_error

        with pytest.raises(TypeError, match="unexpected scout bug"):
            asyncio.run(_run_bug())
        assert not any(
            "unexpected scout bug" in rec.getMessage() and rec.levelno == logging.WARNING for rec in caplog.records
        )
    finally:
        runtime_logger.removeHandler(caplog.handler)


def test_start_runtime_failure_cleanup_wait_ready_and_status_edges(tmp_path: Path) -> None:
    secret_tok = "tok-catchup-fail-secret42"
    cfg_fail = _cfg(tmp_path / "fail_catchup", api_key=secret_tok)
    assert cfg_fail.corpus_root is not None and cfg_fail.lock_path is not None and cfg_fail.status_path is not None
    cfg_fail.corpus_root.mkdir(parents=True)
    (cfg_fail.corpus_root / "doc.md").write_text("# Doc\nTrigger catchup fail.\n", encoding="utf-8")

    def boom_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("Trigger catchup" in t for t in texts):
            raise RuntimeError(f"catchup embed failure key={secret_tok}")
        return topic_embed(texts)

    with pytest.raises(RuntimeError, match="catchup embed failure"):
        start_runtime(cfg_fail, live=False, wait_for_ready=True, embed_fn=boom_embed, lm=None)
    disk_status = json.loads(cfg_fail.status_path.read_text(encoding="utf-8"))
    assert disk_status["lifecycle"] == "stopped"
    assert "catchup embed failure" in disk_status["last_error"]
    assert secret_tok not in disk_status["last_error"]
    probe_lock = filelock.FileLock(str(cfg_fail.lock_path), timeout=0)
    probe_lock.acquire(timeout=0)
    probe_lock.release()

    # Pipeline created before _build_runtime_instance failure -> closes pipeline & releases lock
    cfg_pre = _cfg(tmp_path / "fail_pre_rt")
    assert cfg_pre.corpus_root is not None and cfg_pre.lock_path is not None
    cfg_pre.corpus_root.mkdir(parents=True)
    object.__setattr__(cfg_pre, "queue_maxsize", -1)
    with pytest.raises(ValueError):
        start_runtime(cfg_pre, live=False, wait_for_ready=False, embed_fn=topic_embed, lm=None)
    probe_pre = filelock.FileLock(str(cfg_pre.lock_path), timeout=0)
    probe_pre.acquire(timeout=0)
    probe_pre.release()

    # read_db_chunk_count & recall_once on empty sqlite DB missing 'chunks' table
    cfg_notbl = _cfg(tmp_path / "no_chunks_tbl")
    assert cfg_notbl.corpus_root is not None and cfg_notbl.db_path is not None
    cfg_notbl.corpus_root.mkdir(parents=True)
    cfg_notbl.db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(cfg_notbl.db_path)):
        pass
    assert read_db_chunk_count(cfg_notbl.db_path) == 0
    with pytest.raises(YawRuntimeError) as exc_notbl:
        recall_once(cfg_notbl, "anything")
    assert exc_notbl.value.code == "EMPTY_INDEX"

    # wait_ready / wait_ready_async on catch-up runtime, stop_event abort, _mark_ready stopping, and OSError status
    cfg_wait = _cfg(tmp_path / "wait_catchup")
    assert cfg_wait.corpus_root is not None and cfg_wait.db_path is not None
    cfg_wait.corpus_root.mkdir(parents=True)
    (cfg_wait.corpus_root / "note.md").write_text("# Note\nOrbital booster valve note.\n", encoding="utf-8")

    rt_async = start_runtime(cfg_wait, live=False, wait_for_ready=False, embed_fn=topic_embed, lm=None)
    try:
        assert asyncio.run(wait_ready_async(rt_async, timeout=10.0)) is True
        assert read_db_chunk_count(cfg_wait.db_path) >= 1
        rt_async.stop_event.set()
        assert wait_ready(rt_async) is False
        rt_async.stop_event.clear()
        rt_async.lifecycle = "stopping"
        assert wait_ready(rt_async) is False
        rt_async.lifecycle = "ready"

        status_dir = tmp_path / "status_is_dir"
        status_dir.mkdir(parents=True)
        object.__setattr__(rt_async.config, "status_path", status_dir)
        assert get_status(rt_async).lifecycle == "ready"
    finally:
        close_runtime(rt_async)

    # Live runtime wait_ready INVALID_INPUT, wait_ready_async timeout/error, and _on_error while rt=None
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
            with pytest.raises(YawRuntimeError) as exc_live_wait:
                wait_ready(rt)
            assert exc_live_wait.value.code == "INVALID_INPUT"
            assert await wait_ready_async(rt, timeout=0.02) is False
            fail_on_probe.set()
            gate_ev.set()
            with pytest.raises(RuntimeError, match="live wait_ready_async boom"):
                await wait_ready_async(rt, timeout=10.0)

        # runtime_lifespan(live=False) failing before rt_box["rt"] is populated -> _on_error with active_rt=None
        cfg_nl_err = _cfg(tmp_path / "nonlive_err")
        assert cfg_nl_err.corpus_root is not None
        cfg_nl_err.corpus_root.mkdir(parents=True)
        (cfg_nl_err.corpus_root / "boom.md").write_text("# Boom\nTrigger nonlive init error.\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="nonlive fail"):
            async with runtime_lifespan(
                cfg_nl_err,
                live=False,
                wait_for_ready=True,
                embed_fn=lambda _texts: (_ for _ in ()).throw(RuntimeError("nonlive fail")),
                lm=None,
            ):
                pass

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


def test_aask_cross_mode_busy_wiki_edges_and_scout_worker_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_mode = {"ungrounded": False}

    def _aask_chat(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "orbital", "top_k": 1}}])
        if chat_mode["ungrounded"]:
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"answer": "Bad secret-qa-tok [chunk_id=999999]"}}],
            )
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": "Orbital valve verified"}}])

    srv, state = start_wire_replay_server(chat_responder=_aask_chat)
    hold_embed = threading.Event()
    hold_embed.set()
    entered_hold = threading.Event()

    def gating_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("cross_mode_hold" in t for t in texts):
            entered_hold.set()
            hold_embed.wait(timeout=5.0)
        return topic_embed(texts)

    try:
        # 1. Single-chunk corpus, no wiki_root, queue_maxsize=1: aask happy + error, ask lm=None, cross-mode BUSY
        cfg_no_wiki = replace(
            _cfg(tmp_path / "aask_nowiki", queue_maxsize=1, api_key="secret-qa-tok"),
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
                cfg_no_wiki, live=False, wait_for_ready=True, embed_fn=gating_embed, lm=create_lm(cfg_no_wiki)
            ) as rt:
                # aask happy path
                qa_res = await aask(rt, "What is calibrated?")
                assert qa_res.answer == "Orbital valve verified"
                assert rt.last_error is None

                # aask MODEL_ERROR records last_error
                chat_mode["ungrounded"] = True
                with pytest.raises(YawRuntimeError) as exc_mod:
                    await aask(rt, "Fail QA?")
                assert exc_mod.value.code == "MODEL_ERROR"
                assert rt.last_error is not None and "MODEL_ERROR" in rt.last_error

                # single-chunk expand_neighbors returns empty results & invalid top_k raises INVALID_INPUT
                cid = int((await arecall_payload(rt, "orbital", top_k=1))["results"][0]["chunk_id"])
                assert await aexpand_neighbors_payload(rt, cid, top_k=4) == {"results": []}
                with pytest.raises(YawRuntimeError) as exc_tk:
                    await aexpand_neighbors_payload(rt, cid, top_k=0)
                assert exc_tk.value.code == "INVALID_INPUT"

                # wiki_root=None guards
                assert list_wiki_entries(rt) == []
                with pytest.raises(YawRuntimeError) as exc_rw:
                    read_wiki_entry(rt, "note")
                assert exc_rw.value.code == "INVALID_INPUT"
                with pytest.raises(YawRuntimeError) as exc_ww:
                    await write_wiki_and_sync(rt, slug="note", title="Note", body="Body")
                assert exc_ww.value.code == "INVALID_INPUT"

                # Cross-mode BUSY: async task holds active_queries=1 while sync recall tries _admit_query
                hold_embed.clear()
                t = asyncio.create_task(arecall(rt, "cross_mode_hold", top_k=1))
                try:
                    assert await asyncio.to_thread(entered_hold.wait, 5.0)
                    with pytest.raises(YawRuntimeError) as exc_cross:
                        recall(rt, "sync caller")
                    assert exc_cross.value.code == "BUSY"
                finally:
                    hold_embed.set()
                    _ = await t

                # sync ask() when rt.lm is None
                rt.lm = None
                with pytest.raises(YawRuntimeError) as exc_nolm:
                    ask(rt, "No LM?")
                assert exc_nolm.value.code == "MODEL_ERROR"

        asyncio.run(_run_no_wiki())

        # 2. Wiki arg validation, source dedup/unknown, _await_wiki_card_sync timeout/stop, and scout worker edges
        cfg_wiki = replace(
            _cfg(tmp_path / "wiki_edges"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "wiki_edges" / "wiki",
        )
        assert cfg_wiki.corpus_root is not None and cfg_wiki.wiki_root is not None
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
                hits = await arecall(rt, "orbital", top_k=1)
                cid = int(hits[0].pointer.chunk_id)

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
                await yaw_runtime._process_scout_item(rt, "q", (stale_passage,), rt.lm)

                # Trigger _await_wiki_card_sync stop_event exit + _process_scout_item inactive branches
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

                await yaw_runtime._process_scout_item(rt, "q", hits, rt.lm)

                # Deactivated inside lm_sem & after _run_sync_scout
                rt.stop_event.clear()
                rt.lifecycle = "ready"
                _, _, lm_sem = yaw_runtime._ensure_async_primitives(rt)
                await lm_sem.acquire()
                t_sem = asyncio.create_task(yaw_runtime._process_scout_item(rt, "q", hits, rt.lm))
                await asyncio.sleep(0.02)
                rt.lifecycle = "stopping"
                lm_sem.release()
                await t_sem

                rt.lifecycle = "ready"

                def _deactivating_scout(*_a: Any, **_kw: Any) -> tuple[str, str, str, str]:
                    rt.lifecycle = "stopping"
                    return ("x", "X", "Body", "note")

                with monkeypatch.context() as mp:
                    mp.setattr(yaw_runtime, "synthesize_scout_card", _deactivating_scout)
                    await yaw_runtime._process_scout_item(rt, "q", hits, rt.lm)

                # _run_scout_worker with on_error=None records runtime error
                rt.lifecycle = "ready"
                q_err: asyncio.Queue[tuple[str, tuple[HydratedPassage, ...]]] = asyncio.Queue()
                await q_err.put(("q", hits))
                with monkeypatch.context() as mp:
                    mp.setattr(
                        yaw_runtime,
                        "synthesize_scout_card",
                        lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("worker no cb")),
                    )
                    with pytest.raises(TypeError, match="worker no cb"):
                        await yaw_runtime._run_scout_worker(rt, q_err, rt.lm, on_error=None)
                assert rt.lifecycle == "error"
                assert rt.last_error is not None and "worker no cb" in rt.last_error

        try:
            asyncio.run(_run_wiki_edges())
        finally:
            hold_wiki_embed.set()
    finally:
        hold_embed.set()
        srv.shutdown()
        srv.server_close()
