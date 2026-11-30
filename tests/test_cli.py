"""Unmocked integration tests for yaw.cli, yaw.__main__, and real detached daemon lifecycle."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import runpy
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import filelock
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str

from tests.wire_replay import free_port, start_wire_replay_server, tool_reply
from yaw.core import YawConfig, load_config, write_text_atomic
from yaw.datasets import prepare_dataset_bundle
from yaw.mcp_server import create_mcp_app, serve_http
from yaw.pipeline import DspyBatchEmbedder, close_pipeline, start_pipeline, update_pipeline_once
from yaw.qa import build_qa_agent
from yaw.retrieval import build_retrieval_index, fetch_chunk_pointers, open_readonly_db
from yaw.runtime import acquire_daemon_control, control_token_path, runtime_lifespan
from yaw.wiki import WikiCardSource, write_wiki_card

_CID_IN_TEXT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def _write_toml(
    root: Path,
    *,
    port: int,
    http_port: int | None = None,
    api_key: str = "super-secret-cli-key-999",
    chunk_size: int = 160,
    chunk_overlap: int = 20,
    min_chunk_size: int = 20,
    wiki_root: str | None = None,
) -> Path:
    toml_path = root / "yaw.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    mcp_port = http_port if http_port is not None else free_port()
    toml_path.write_text(
        "\n".join(
            [
                "[paths]",
                'corpus_root = "corpus"',
                *([f'wiki_root = "{wiki_root}"'] if wiki_root is not None else []),
                'db_path = ".yaw/yaw.db"',
                'lock_path = ".yaw/yaw.db.lock"',
                'state_dir = ".yaw/coco_lmdb"',
                'log_path = ".yaw/yaw.log"',
                'status_path = ".yaw/status.json"',
                'compiled_program_path = ".yaw/compiled_program.json"',
                "",
                "[ingestion]",
                f"chunk_size = {chunk_size}",
                f"chunk_overlap = {chunk_overlap}",
                f"min_chunk_size = {min_chunk_size}",
                "",
                "[inference]",
                f'base_url = "http://127.0.0.1:{port}/v1"',
                f'api_key = "{api_key}"',
                'provider = "openai"',
                'embedding_model = "embeddinggemma-2"',
                'qa_model = "gemma-4-e4b"',
                "react_max_iters = 4",
                "",
                "[runtime]",
                'http_host = "127.0.0.1"',
                f"http_port = {mcp_port}",
                'http_path = "/mcp"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return toml_path


def _index_corpus(cfg: YawConfig) -> None:
    session = start_pipeline(cfg, live=False, embed_fn=DspyBatchEmbedder(cfg))
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)


def _prepare_sample_bundle(root: Path, *, dataset_name: str = "sample", total_questions: int = 6) -> Path:
    corpus_rows = [
        {
            "idx": "doc_apollo",
            "title": "Apollo Mission",
            "text": "Neil Armstrong served as commander of Apollo 11 on the lunar surface.",
        },
        {
            "idx": "doc_instrument",
            "title": "Wapakoneta Music",
            "text": "Neil Armstrong played the XylophoneZither instrument during childhood in Ohio.",
        },
        {
            "idx": "doc_booster",
            "title": "Booster Spec",
            "text": "Orbital booster stage separation relies on the cryo valve specification.",
        },
        {
            "idx": "doc_fjord",
            "title": "Bergen Harbor",
            "text": "Nordic glacier water feeds the deep Bergen fjord harbor year round.",
        },
        {
            "idx": "doc_optics",
            "title": "Prism Optics",
            "text": "The observatory telescope mirror aligns with a fused silica prism lens.",
        },
        {
            "idx": "doc_foundry",
            "title": "Copper Alloy",
            "text": "Copper smelter furnace temperatures control bronze alloy density in the foundry.",
        },
    ]
    question_rows = [
        {
            "question": "Who commanded Apollo 11 on the lunar surface?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo Mission\nNeil Armstrong served as commander of Apollo 11 on the lunar surface."],
        },
        {
            "question": "What childhood instrument did Neil Armstrong play in Ohio?",
            "answer": "XylophoneZither",
            "gold_docs": [
                "Wapakoneta Music\nNeil Armstrong played the XylophoneZither instrument during childhood in Ohio."
            ],
        },
        {
            "question": "Which valve governs orbital booster stage separation?",
            "answer": "cryo valve",
            "gold_docs": ["Booster Spec\nOrbital booster stage separation relies on the cryo valve specification."],
        },
        {
            "question": "What feeds the deep Bergen fjord harbor?",
            "answer": "Nordic glacier water",
            "gold_docs": ["Bergen Harbor\nNordic glacier water feeds the deep Bergen fjord harbor year round."],
        },
        {
            "question": "What aligns with the observatory telescope mirror?",
            "answer": "fused silica prism lens",
            "gold_docs": ["Prism Optics\nThe observatory telescope mirror aligns with a fused silica prism lens."],
        },
        {
            "question": "What controls bronze alloy density in the foundry?",
            "answer": "Copper smelter furnace temperatures",
            "gold_docs": [
                "Copper Alloy\nCopper smelter furnace temperatures control bronze alloy density in the foundry."
            ],
        },
    ]
    question_rows.extend(
        {
            "question": f"OffsetCheck question {idx}: who commanded Apollo 11?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo Mission\nNeil Armstrong served as commander of Apollo 11 on the lunar surface."],
        }
        for idx in range(len(question_rows), total_questions)
    )
    src_dir = root / f"_raw_src_{dataset_name}"
    src_dir.mkdir(parents=True, exist_ok=True)
    c_path = src_dir / "corpus.json"
    q_path = src_dir / "questions.json"
    c_path.write_text(json.dumps(corpus_rows), encoding="utf-8")
    q_path.write_text(json.dumps(question_rows), encoding="utf-8")
    return prepare_dataset_bundle(dataset_name, c_path, q_path, root / "outputs" / "datasets").root


def _readyz_get(port: int) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/readyz", timeout=2.0) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
        return code


def test_cli_module_import_skips_optimize_datasets_and_optuna() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, yaw.cli; "
                "assert 'yaw.optimize' not in sys.modules; "
                "assert 'yaw.datasets' not in sys.modules; "
                "assert 'optuna' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_help_exit_codes_and_global_flag_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from yaw.cli import cli_entrypoint, main

    assert main(["--help"]) == 0
    assert "daemon" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["yaw", "--help"])
    with pytest.raises(SystemExit) as exited_main:
        runpy.run_module("yaw", run_name="__main__", alter_sys=True)
    assert exited_main.value.code == 0
    assert "daemon" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exited_entry:
        cli_entrypoint()
    assert exited_entry.value.code == 0
    _ = capsys.readouterr()

    for bad_argv in (
        [],
        ["unknown"],
        ["index"],
        ["graph"],
        ["dspy"],
        ["daemon"],
        ["optimize"],
        ["config"],
        ["recall", "query", "--unknown-flag"],
    ):
        assert main(bad_argv) == 2
        _ = capsys.readouterr()

    toml_path = _write_toml(tmp_path, port=free_port(), api_key="secret-token-err-42")
    missing_toml = tmp_path / "missing.toml"
    assert main(["--json", "config", "show", "--config", str(missing_toml)]) == 1
    err_json = json.loads(capsys.readouterr().err)
    assert "error" in err_json and "Configuration file not found" in err_json["error"]

    # Non-config command failing before load_config and pending secret containing backslash escaping
    assert main(["qa", "hi", "--config", str(missing_toml)]) == 1
    assert "Configuration file not found" in capsys.readouterr().err
    assert main(["config", "set", "api_key", '"bad\\q"secret"', "--config", str(toml_path), "--json"]) == 1
    escaped_err = capsys.readouterr().err
    assert "bad" not in escaped_err and "secret" not in escaped_err and "[REDACTED]" in escaped_err

    for bad_exec in (
        ["recall", "   ", "--config", str(toml_path)],
        ["recall", "q", "--top-k", "0", "--config", str(toml_path)],
        ["recall", "q", "--top-k", "21", "--config", str(toml_path)],
        ["qa", "   ", "--config", str(toml_path)],
    ):
        assert main(bad_exec) == 1
        assert "[INVALID_INPUT]" in capsys.readouterr().err
    for stopped_exec in (
        ["recall", "q", "--config", str(toml_path)],
        ["qa", "What happened?", "--config", str(toml_path)],
    ):
        assert main(stopped_exec) == 1
        assert "[NOT_READY]" in capsys.readouterr().err

    outputs: list[dict[str, Any]] = []
    for argv in (
        ["--json", "--config", str(toml_path), "config", "show"],
        ["config", "--json", "show", "--config", str(toml_path)],
        ["config", "show", "--config", str(toml_path), "--json"],
    ):
        assert main(argv) == 0
        outputs.append(json.loads(capsys.readouterr().out))
    assert outputs[0] == outputs[1] == outputs[2]


def test_cli_config_show_get_set_and_secret_redaction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    toml_path = _write_toml(tmp_path, port=free_port(), api_key="super-secret-cli-key-999")

    assert main(["config", "show", "--config", str(toml_path), "--json"]) == 0
    show_out = capsys.readouterr().out
    assert "super-secret-cli-key-999" not in show_out
    assert json.loads(show_out)["api_key"] == "[REDACTED]"

    assert main(["config", "get", "api_key", "--config", str(toml_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"key": "api_key", "value": "[REDACTED]"}

    assert main(["config", "get", "inference.api_key", "--config", str(toml_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"key": "inference.api_key", "value": "[REDACTED]"}

    assert main(["config", "get", "--config", str(toml_path), "--json"]) == 0
    get_all = json.loads(capsys.readouterr().out)
    assert get_all["api_key"] == "[REDACTED]"

    assert main(["config", "get", "chunk_size", "--config", str(toml_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"key": "chunk_size", "value": 160}

    assert main(["config", "set", "chunk_size", "800", "--config", str(toml_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"key": "ingestion.chunk_size", "value": 800}
    assert load_config(toml_path).chunk_size == 800

    assert main(["config", "set", "api_key", "rotated-secret-key-777", "--config", str(toml_path), "--json"]) == 0
    set_out = capsys.readouterr().out
    assert "rotated-secret-key-777" not in set_out
    assert json.loads(set_out) == {"key": "inference.api_key", "value": "[REDACTED]"}
    assert load_config(toml_path).api_key == "rotated-secret-key-777"

    assert main(["config", "get", "nonexistent_key", "--config", str(toml_path), "--json"]) == 1
    assert "error" in json.loads(capsys.readouterr().err)

    assert main(["config", "set", "chunk_size", "100.5", "--config", str(toml_path), "--json"]) == 1
    float_err = json.loads(capsys.readouterr().err)["error"]
    assert "INVALID_INPUT" in float_err
    assert load_config(toml_path).chunk_size == 800

    # Config command failures redact both existing cfg.api_key and failing `set api_key <secret>` values
    assert main(["config", "get", "rotated-secret-key-777", "--config", str(toml_path), "--json"]) == 1
    err_existing = capsys.readouterr().err
    assert "rotated-secret-key-777" not in err_existing and "[REDACTED]" in err_existing

    assert (
        main(["config", "set", "api_key", '"failing-secret-token-888"bad"', "--config", str(toml_path), "--json"]) == 1
    )
    err_pending = capsys.readouterr().err
    assert "failing-secret-token-888" not in err_pending and "[REDACTED]" in err_pending

    # Text-mode outputs (non-JSON) also redact secrets and format values cleanly
    assert main(["config", "show", "--config", str(toml_path)]) == 0
    txt_show = capsys.readouterr().out
    assert "api_key = [REDACTED]" in txt_show and "rotated-secret-key-777" not in txt_show

    assert main(["config", "get", "chunk_size", "--config", str(toml_path)]) == 0
    assert capsys.readouterr().out.strip() == "800"

    assert main(["config", "set", "chunk_size", "700", "--config", str(toml_path)]) == 0
    assert capsys.readouterr().out.strip() == "ingestion.chunk_size = 700"


def test_cli_recall_and_daemon_status_strict_readonly_zero_write_locks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from yaw.cli import main

    srv, counts = start_wire_replay_server()
    try:
        toml_path = _write_toml(tmp_path, port=srv.server_port, api_key="secret-readonly-key-321")
        cfg = load_config(toml_path)
        assert cfg.corpus_root and cfg.lock_path and cfg.state_dir and cfg.status_path and cfg.db_path
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)

        # Fresh workspace with no .yaw directory: daemon status + stopped recall/qa create ZERO files or SQLite opens
        fresh_ws = tmp_path / "fresh_ws"
        fresh_ws.mkdir()
        fresh_toml = _write_toml(fresh_ws, port=srv.server_port)
        assert main(["daemon", "status", "--config", str(fresh_toml), "--json"]) == 0
        fresh_st = json.loads(capsys.readouterr().out)
        assert fresh_st["lifecycle"] == "stopped" and fresh_st["num_chunks"] == 0
        assert not (fresh_ws / ".yaw").exists()

        for stopped_argv in (
            ["recall", "anything", "--config", str(fresh_toml), "--json"],
            ["qa", "Anything?", "--config", str(fresh_toml), "--json"],
        ):
            t0 = time.monotonic()
            assert main(stopped_argv) == 1
            assert time.monotonic() - t0 < 0.5
            assert "[NOT_READY]" in json.loads(capsys.readouterr().err)["error"]
        assert not (fresh_ws / ".yaw").exists()

        # Corrupt/non-SQLite db_path + stopped daemon proves 0 SQLite opens during recall/qa fail-fast
        write_text_atomic(cfg.db_path, "not-a-sqlite-file")
        for stopped_argv in (
            ["recall", "anything", "--config", str(toml_path)],
            ["qa", "Anything?", "--config", str(toml_path)],
        ):
            t0 = time.monotonic()
            assert main(stopped_argv) == 1
            assert time.monotonic() - t0 < 0.5
            assert "[NOT_READY]" in capsys.readouterr().err
        cfg.db_path.unlink()
        assert counts["embeddings"] == 0 and counts["chat"] == 0

        # Populate corpus so daemon status reports real chunk count when stopped
        (cfg.corpus_root / "multi.md").write_text(
            "# Booster Manual\nOrbital booster stage valve specification.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "backup.md").write_text(
            "# Booster Backup\nOrbital booster backup valve specification for emergency shutoff.\n",
            encoding="utf-8",
        )
        _index_corpus(cfg)
        counts["chat"] = 0

        # Hold yaw.db.lock externally without control.token: recall/qa fail fast NOT_READY; daemon status stays stopped
        cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
        held = filelock.FileLock(str(cfg.lock_path), timeout=0)
        held.acquire()
        try:
            assert main(["recall", "orbital booster", "--top-k", "2", "--config", str(toml_path), "--json"]) == 1
            assert "[NOT_READY]" in json.loads(capsys.readouterr().err)["error"]
            assert main(["qa", "What booster?", "--config", str(toml_path), "--json"]) == 1
            assert "[NOT_READY]" in json.loads(capsys.readouterr().err)["error"]

            assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
            st_payload = json.loads(capsys.readouterr().out)
            assert st_payload["lifecycle"] == "stopped"
            assert st_payload["provider_ready"] is False
            assert st_payload["sync_state"] == "idle"
            assert st_payload["pid"] is None
            assert st_payload["num_chunks"] >= 2

            # Lock held + control.token present (with /status unreachable) reports lifecycle="starting"
            tok_path = control_token_path(cfg)
            write_text_atomic(tok_path, "starting-token")
            assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
            starting_st = json.loads(capsys.readouterr().out)
            assert starting_st["lifecycle"] == "starting" and starting_st["sync_state"] == "syncing"
            tok_path.unlink(missing_ok=True)
        finally:
            held.release()

        # Unheld lock file on disk exercises _is_lock_held acquire+release -> False
        cfg.lock_path.touch()
        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["lifecycle"] == "stopped"

        # Stale status.json + stale control.token when lock is free must normalize to stopped without mutating files
        tok_path = control_token_path(cfg)
        write_text_atomic(tok_path, "stale-token-leftover")
        stale_status = json.dumps(
            {
                "lifecycle": "ready",
                "provider_ready": True,
                "sync_state": "syncing",
                "queue_depth": 4,
                "active_op": "qa",
                "last_error": f"Failed with key={cfg.api_key} Bearer tok_xyz",
                "last_sync_at": 1234.5,
                "pid": 999999,
                "num_chunks": 1,
            }
        )
        write_text_atomic(cfg.status_path, stale_status)
        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
        norm_st = json.loads(capsys.readouterr().out)
        assert norm_st["lifecycle"] == "stopped"
        assert norm_st["provider_ready"] is False
        assert norm_st["sync_state"] == "idle"
        assert norm_st["queue_depth"] == 0
        assert norm_st["active_op"] is None
        assert norm_st["pid"] is None
        assert norm_st["num_chunks"] >= 2
        assert cfg.api_key not in str(norm_st["last_error"]) and "tok_xyz" not in str(norm_st["last_error"])
        assert tok_path.is_file() and cfg.status_path.read_text(encoding="utf-8") == stale_status

        # Fresh uninitialized workspace creates zero files on daemon status
        fresh_root = tmp_path / "fresh_ws_uninit"
        fresh_root.mkdir()
        fresh_toml = _write_toml(fresh_root, port=srv.server_port, http_port=free_port())
        fresh_cfg = load_config(fresh_toml)
        assert main(["daemon", "status", "--config", str(fresh_toml), "--json"]) == 0
        fresh_st = json.loads(capsys.readouterr().out)
        assert fresh_st["lifecycle"] == "stopped" and fresh_st["num_chunks"] == 0
        assert fresh_cfg.state_dir is not None and not fresh_cfg.state_dir.exists()

        # Non-dict and corrupt status.json must fail fast (exit 1), never silently suppressed
        cfg.status_path.write_text("[1, 2, 3]", encoding="utf-8")
        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 1
        assert "Invalid status payload" in json.loads(capsys.readouterr().err)["error"]
        cfg.status_path.write_text("{corrupt json", encoding="utf-8")
        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 1
        assert "error" in json.loads(capsys.readouterr().err)
    finally:
        srv.shutdown()
        srv.server_close()


def _wait_cli_daemon_ready(port: int) -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            if _readyz_get(port) == 200:
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.05)
    pytest.fail(f"Daemon on port {port} did not become ready")


def test_cli_qa_and_program_loading_over_loopback_http(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    seen_messages: list[str] = []

    def chat_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        blob = json.dumps(msgs)
        seen_messages.append(blob)
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        cids = [int(m.group(1)) for m in _CID_IN_TEXT_RE.finditer(blob)]
        if not has_tool_obs or not cids:
            return 200, tool_reply("Search corpus", [{"name": "search_passages", "args": {"query": "Apollo 11"}}])
        return 200, tool_reply(
            "Submit grounded answer",
            [{"name": "submit", "args": {"answer": f"Neil Armstrong [chunk_id={cids[0]}]"}}],
        )

    srv, _ = start_wire_replay_server(chat_responder=chat_responder)
    try:
        # 1. Live serve_http roundtrips for recall, qa, compiled_program.json loading, and token error mapping
        toml_path = _write_toml(tmp_path, port=srv.server_port)
        cfg = load_config(toml_path)
        assert cfg.corpus_root and cfg.db_path and cfg.compiled_program_path
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        (cfg.corpus_root / "apollo.md").write_text(
            "# Apollo 11\nNeil Armstrong served as commander of Apollo 11 on the lunar surface.\n",
            encoding="utf-8",
        )

        def _dummy_tool(query: str) -> str:
            return query

        tools: list[Callable[..., Any]] = [_dummy_tool]
        opt_agent = build_qa_agent(tools, max_iters=cfg.react_max_iters)
        assert opt_agent.react.signature is not None
        opt_agent.react.signature = opt_agent.react.signature.with_instructions("CLI_OPT_PROG_MARKER")
        for implicit_name in ("qa_program.json", "optimize_program.json"):
            opt_prog = cfg.workspace_root / ".yaw" / implicit_name
            opt_prog.parent.mkdir(parents=True, exist_ok=True)
            opt_agent.save(str(opt_prog), save_program=False)

        t_srv = threading.Thread(target=lambda: serve_http(cfg), daemon=True)
        t_srv.start()
        try:
            _wait_cli_daemon_ready(cfg.http_port)

            with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
                idx = build_retrieval_index(conn)

            assert main(["qa", "Who commanded Apollo 11?", "--config", str(toml_path), "--json"]) == 0
            qa_out = json.loads(capsys.readouterr().out)
            assert "Neil Armstrong" in qa_out["answer"]
            assert qa_out["turns"] >= 1
            assert len(qa_out["citations"]) == 1
            assert idx.pos_of(qa_out["citations"][0]["chunk_id"]) is not None
            assert not any("CLI_OPT_PROG_MARKER" in m for m in seen_messages)

            seen_messages.clear()
            comp_agent = build_qa_agent(tools, max_iters=cfg.react_max_iters)
            assert comp_agent.react.signature is not None
            comp_agent.react.signature = comp_agent.react.signature.with_instructions("CLI_COMPILED_PROG_MARKER")
            comp_agent.save(str(cfg.compiled_program_path), save_program=False)

            assert main(["qa", "Who commanded Apollo 11?", "--config", str(toml_path), "--json"]) == 0
            _ = json.loads(capsys.readouterr().out)
            assert any("CLI_COMPILED_PROG_MARKER" in m for m in seen_messages)

            assert main(["recall", "Apollo 11", "--top-k", "1", "--config", str(toml_path)]) == 0
            recall_txt = capsys.readouterr().out
            assert "certainty: log_bf=" in recall_txt and "coverage=" in recall_txt and "[chunk_id=" in recall_txt

            assert main(["qa", "Who commanded Apollo 11?", "--config", str(toml_path)]) == 0
            assert "Neil Armstrong" in capsys.readouterr().out

            assert main(["recall", "   ", "--config", str(toml_path)]) == 1
            assert "[INVALID_INPUT]" in capsys.readouterr().err

            tok_path = control_token_path(cfg)
            real_tok = tok_path.read_text(encoding="ascii").strip()
            write_text_atomic(tok_path, "wrong-token")
            try:
                assert main(["recall", "Apollo 11", "--config", str(toml_path), "--json"]) == 1
                assert "[CONSISTENCY_ERROR]" in json.loads(capsys.readouterr().err)["error"]
            finally:
                write_text_atomic(tok_path, real_tok)

            assert _http_post_stop(cfg.http_port, real_tok) == 200
            t_srv.join(timeout=10.0)
            assert not t_srv.is_alive()
        finally:
            if t_srv.is_alive() and control_token_path(cfg).is_file():
                _http_post_stop(cfg.http_port, control_token_path(cfg).read_text(encoding="ascii").strip())
                t_srv.join(timeout=5.0)

        # 2. Empty live daemon -> recall returns {"results": []} and qa exits 1 [EMPTY_INDEX]
        empty_ws = tmp_path / "empty_live"
        empty_ws.mkdir()
        empty_toml = _write_toml(empty_ws, port=srv.server_port)
        empty_cfg = load_config(empty_toml)
        assert empty_cfg.corpus_root is not None
        empty_cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        t_empty = threading.Thread(target=lambda: serve_http(empty_cfg), daemon=True)
        t_empty.start()
        try:
            _wait_cli_daemon_ready(empty_cfg.http_port)
            assert main(["recall", "anything", "--config", str(empty_toml), "--json"]) == 0
            assert json.loads(capsys.readouterr().out) == {"results": []}
            assert main(["recall", "anything", "--config", str(empty_toml)]) == 0
            assert capsys.readouterr().out.strip() == "No matching passages found."
            assert main(["qa", "Anything?", "--config", str(empty_toml), "--json"]) == 1
            assert "[EMPTY_INDEX]" in json.loads(capsys.readouterr().err)["error"]
            empty_tok = control_token_path(empty_cfg).read_text(encoding="ascii").strip()
            assert _http_post_stop(empty_cfg.http_port, empty_tok) == 200
            t_empty.join(timeout=10.0)
            assert not t_empty.is_alive()
        finally:
            if t_empty.is_alive() and control_token_path(empty_cfg).is_file():
                _http_post_stop(empty_cfg.http_port, control_token_path(empty_cfg).read_text(encoding="ascii").strip())
                t_empty.join(timeout=5.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_optimize_dspy_and_rejects_optuna(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    assert main(["optimize", "--help"]) == 0
    help_out = capsys.readouterr().out
    assert "{dspy}" in help_out
    assert "optuna" not in help_out

    assert main(["optimize", "optuna"]) == 2
    assert "invalid choice" in capsys.readouterr().err

    bundle = _prepare_sample_bundle(tmp_path, dataset_name="sample")
    bundle_14 = _prepare_sample_bundle(tmp_path, dataset_name="sample14", total_questions=14)
    seen_chat_blobs: list[str] = []

    def assert_direct_bundle_md_indexing(forbidden_stage: str, database: str) -> None:
        assert not (tmp_path / ".yaw" / forbidden_stage).exists()
        md_files = {
            p.name: p.read_text(encoding="utf-8") for p in (bundle / "documents").iterdir() if p.suffix == ".md"
        }
        assert md_files
        with contextlib.closing(open_readonly_db(tmp_path / ".yaw" / database)) as conn:
            rows = conn.execute("SELECT rel_path, source_hash, title FROM chunks").fetchall()
            assert rows
            assert {r[0] for r in rows} == set(md_files)
            assert all(
                r[1] == fingerprint_str("\n".join(md_files[r[0]].splitlines())).hex()
                and r[2] == md_files[r[0]].splitlines()[0].lstrip("#").strip()
                and r[2] != ""
                for r in rows
            )

    def chat_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        sys_text = str(msgs[0].get("content", "")) if msgs else ""
        blob = json.dumps(msgs)
        seen_chat_blobs.append(blob)
        if "improved_instruction" in sys_text:
            return 200, tool_reply(
                "Submit concise instruction",
                [{"name": "submit", "args": {"improved_instruction": "Use search_passages concisely."}}],
            )
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        cids = [int(m.group(1)) for m in _CID_IN_TEXT_RE.finditer(blob)]
        if not has_tool_obs or not cids:
            return 200, tool_reply(
                "Search passages", [{"name": "search_passages", "args": {"query": "Apollo 11", "top_k": 3}}]
            )
        cid = cids[0]
        ans = f"Neil Armstrong [chunk_id={cid}]" if "Apollo" in blob else f"XylophoneZither [chunk_id={cid}]"
        return 200, tool_reply("Submit answer", [{"name": "submit", "args": {"answer": ans}}])

    srv, _ = start_wire_replay_server(chat_responder=chat_responder)
    try:
        toml_path = _write_toml(tmp_path, port=srv.server_port)
        assert (
            main(
                [
                    "optimize",
                    "optuna",
                    "--dataset",
                    "2wikimultihopqa",
                    "--config",
                    str(toml_path),
                ]
            )
            == 2
        )
        assert "optuna" in capsys.readouterr().err

        assert (
            main(
                [
                    "optimize",
                    "dspy",
                    "--config",
                    str(toml_path),
                    "--dataset",
                    str(bundle),
                    "--auto",
                    "light",
                    "--max-metric-calls",
                    "4",
                ]
            )
            == 1
        )
        assert "mutually exclusive" in capsys.readouterr().err

        assert (
            main(
                [
                    "optimize",
                    "dspy",
                    "--config",
                    str(toml_path),
                    "--dataset",
                    str(bundle),
                    "--max-queries",
                    "4",
                    "--query-offset",
                    "0",
                    "--max-metric-calls",
                    "6",
                    "--fresh",
                    "--json",
                ]
            )
            == 0
        )
        dspy_res = json.loads(capsys.readouterr().out)
        program = Path(dspy_res["program_path"])
        assert program.is_file()
        assert_direct_bundle_md_indexing("dspy_corpus", "optimize_yaw.db")
        assert json.loads(program.with_name("dspy_gepa_audit.json").read_text(encoding="utf-8")) == dspy_res

        # Omitting --query-offset honors [optimization] query_offset = 10 from yaw.toml for dspy
        seen_chat_blobs.clear()
        offset_ws = tmp_path / "offset_ws"
        offset_ws.mkdir()
        offset_toml = _write_toml(offset_ws, port=srv.server_port)
        offset_toml.write_text(
            offset_toml.read_text(encoding="utf-8") + "\n[optimization]\nquery_offset = 10\n",
            encoding="utf-8",
        )
        assert (
            main(
                [
                    "optimize",
                    "dspy",
                    "--config",
                    str(offset_toml),
                    "--dataset",
                    str(bundle_14),
                    "--max-queries",
                    "4",
                    "--max-metric-calls",
                    "4",
                    "--fresh",
                    "--json",
                ]
            )
            == 0
        )
        offset_res = json.loads(capsys.readouterr().out)
        assert offset_res["train_size"] + offset_res["val_size"] == 4
        joined_chats = "\n".join(seen_chat_blobs)
        assert "OffsetCheck question 10" in joined_chats
        assert "OffsetCheck question 6" not in joined_chats
        assert not (offset_ws / ".yaw" / "dspy_corpus").exists()
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("force", [False, True])
def test_cli_optimizer_interrupt_during_provider_request(tmp_path: Path, force: bool) -> None:
    requested, release = threading.Event(), threading.Event()

    def stalled_chat(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        requested.set()
        assert release.wait(timeout=60)
        return 200, tool_reply("Finish", [{"name": "finish", "args": {"answer": "Neil Armstrong"}}])

    srv, _ = start_wire_replay_server(chat_responder=stalled_chat)
    toml_path = _write_toml(tmp_path, port=srv.server_port)
    bundle = _prepare_sample_bundle(tmp_path)
    cfg = load_config(toml_path).for_optimization(None)
    assert cfg.db_path and cfg.lock_path
    command = (
        [sys.executable, "-m", "yaw"]
        if force
        else [sys.executable, "-c", "from yaw.cli import cli_entrypoint; cli_entrypoint()"]
    )
    proc = subprocess.Popen(
        [
            *command,
            "optimize",
            "dspy",
            "--config",
            str(toml_path),
            "--dataset",
            str(bundle),
            "--max-queries",
            "4",
            "--query-offset",
            "0",
            "--max-metric-calls",
            "6",
        ],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    sig = signal.SIGBREAK if os.name == "nt" else signal.SIGINT
    interrupted = threading.Event()
    errors: list[str] = []

    def read_errors() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            errors.append(line)
            if "Interrupt received; signal again to force exit." in line:
                interrupted.set()

    reader = threading.Thread(target=read_errors, daemon=True)
    reader.start()
    try:
        assert requested.wait(timeout=40), "Optimizer never reached the loopback provider"
        assert proc.poll() is None
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else sig)
        assert interrupted.wait(timeout=5), "First signal was not dispatched"
        if force:
            assert proc.poll() is None, "Blocked provider should keep a worker alive"
            proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else sig)
        else:
            release.set()
        proc.wait(timeout=15)
        reader.join(timeout=5)
        assert not reader.is_alive()
        stderr = "".join(errors)
        assert proc.returncode == 128 + sig, stderr
        assert "KeyboardInterrupt" not in stderr
        if not force:
            assert stderr.splitlines()[-1] == "Interrupted."
            status = json.loads(cfg.db_path.with_name("dspy_status.json").read_text(encoding="utf-8"))
            assert status == {"state": "interrupted", "pid": None}
        with filelock.FileLock(str(cfg.lock_path), timeout=0):
            pass
    finally:
        release.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        reader.join(timeout=5)
        if proc.stderr is not None:
            proc.stderr.close()
        srv.shutdown()
        srv.server_close()


def _http_post_stop(port: int, token: str) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("POST", "/_internal/stop", headers={"Host": f"127.0.0.1:{port}", "X-Yaw-Control-Token": token})
        return int(conn.getresponse().status)
    finally:
        conn.close()


def _http_get_json(port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}", "Connection": "close"})
        resp = conn.getresponse()
        return int(resp.status), json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_cli_daemon_detached_start_status_stop_and_foreground_run_control(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from yaw.cli import main

    srv, _ = start_wire_replay_server()
    mcp_port = free_port()
    toml_path = _write_toml(tmp_path, port=srv.server_port, http_port=mcp_port)
    cfg = load_config(toml_path)
    assert cfg.corpus_root and cfg.lock_path and cfg.state_dir
    cfg.corpus_root.mkdir(parents=True, exist_ok=True)
    (cfg.corpus_root / "note.md").write_text("# Apollo\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")
    tok_path = control_token_path(cfg)

    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "yaw", *args],
            check=False,
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=45,
        )

    run_proc: subprocess.Popen[str] | None = None
    try:
        # Stopping when not running must fail NOT_READY without creating/touching control.token
        assert main(["daemon", "stop", "--config", str(toml_path), "--json"]) == 1
        assert "NOT_READY" in json.loads(capsys.readouterr().err)["error"]
        assert not tok_path.exists()

        started = _run_cli("daemon", "start", "--config", str(toml_path), "--json")
        assert started.returncode == 0, started.stderr
        start_data = json.loads(started.stdout)
        started_pid = int(start_data["pid"])
        assert started_pid > 0
        assert start_data["lifecycle"] == "ready"
        assert start_data["provider_ready"] is True
        assert start_data["num_chunks"] >= 1
        assert not (cfg.state_dir / "daemon.pid").exists()
        assert tok_path.is_file()
        if os.name != "nt":
            assert stat.S_IMODE(tok_path.stat().st_mode) == 0o600
        tok_value = tok_path.read_text(encoding="ascii").strip()
        assert len(tok_value) == 64
        assert _readyz_get(mcp_port) == 200

        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
        live_data = json.loads(capsys.readouterr().out)
        assert live_data["lifecycle"] == "ready"
        assert live_data["pid"] == started_pid
        assert live_data["num_chunks"] >= 1

        # Second start must fail BUSY and preserve active control.token
        assert main(["daemon", "start", "--config", str(toml_path), "--json"]) == 1
        assert "BUSY" in json.loads(capsys.readouterr().err)["error"]
        assert tok_path.read_text(encoding="ascii").strip() == tok_value

        assert main(["daemon", "stop", "--config", str(toml_path), "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {"lifecycle": "stopped"}
        assert not tok_path.exists()
        assert not (cfg.state_dir / "daemon.pid").exists()

        # Verify TCP port & yaw.db.lock were both released cleanly
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("127.0.0.1", mcp_port))
        lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
        lock.acquire(timeout=0)
        lock.release()

        assert main(["daemon", "status", "--config", str(toml_path), "--json"]) == 0
        after_data = json.loads(capsys.readouterr().out)
        assert after_data["lifecycle"] == "stopped"
        assert after_data["pid"] is None

        # Foreground `daemon run` must keep stdout clean (no YAW_LISTENING) and stop via HTTP control.token
        run_proc = subprocess.Popen(
            [sys.executable, "-m", "yaw", "daemon", "run", "--config", str(toml_path)],
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if run_proc.poll() is not None:
                pytest.fail(f"daemon run exited early: {run_proc.stderr.read() if run_proc.stderr else ''}")
            try:
                if _readyz_get(mcp_port) == 200:
                    break
            except OSError:
                pass
            time.sleep(0.1)
        st_code, st_body = _http_get_json(mcp_port, "/status")
        assert st_code == 200 and st_body["pid"] > 0
        assert not (cfg.state_dir / "daemon.pid").exists()
        run_tok = tok_path.read_text(encoding="ascii").strip()
        assert _http_post_stop(mcp_port, run_tok) == 200
        assert run_proc.wait(timeout=15) == 0
        stdout_text = run_proc.stdout.read() if run_proc.stdout is not None else ""
        assert "YAW_LISTENING" not in stdout_text
        if run_proc.stdout is not None:
            run_proc.stdout.close()
        if run_proc.stderr is not None:
            run_proc.stderr.close()
        run_proc = None
        assert not tok_path.exists()
    finally:
        if tok_path.is_file():
            with contextlib.suppress(OSError):
                _http_post_stop(mcp_port, tok_path.read_text(encoding="ascii").strip())
        if run_proc is not None and run_proc.poll() is None:
            run_proc.kill()
            run_proc.wait(timeout=5)
        srv.shutdown()
        srv.server_close()


def test_cli_daemon_start_503_rollback_stops_child_and_releases_bind(tmp_path: Path) -> None:
    class _Fail500Handler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = json.dumps({"error": {"message": "embed backend 500"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    err_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fail500Handler)
    err_thread = threading.Thread(target=err_srv.serve_forever, daemon=True)
    err_thread.start()
    try:
        mcp_port = free_port()
        toml_path = _write_toml(tmp_path, port=int(err_srv.server_address[1]), http_port=mcp_port)
        cfg = load_config(toml_path)
        assert cfg.corpus_root is not None and cfg.lock_path is not None
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        (cfg.corpus_root / "boom.md").write_text("# Boom\nTrigger startup 503 failure.\n", encoding="utf-8")

        res = subprocess.run(
            [sys.executable, "-m", "yaw", "daemon", "start", "--config", str(toml_path), "--json"],
            check=False,
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert res.returncode == 1
        err_obj = json.loads(res.stderr)
        assert "NOT_READY" in err_obj["error"]
        assert not control_token_path(cfg).exists()

        # Rollback must have cleanly shut down the child, freeing both yaw.db.lock and TCP bind
        lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
        lock.acquire(timeout=0)
        lock.release()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("127.0.0.1", mcp_port))
    finally:
        err_srv.shutdown()
        err_srv.server_close()
        err_thread.join(timeout=5.0)


def test_cli_daemon_start_lifespan_http_reset_wraps_not_ready_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_key = "super-secret-startup-reset-key"
    mcp_port = free_port()
    toml_path = _write_toml(tmp_path, port=free_port(), http_port=mcp_port, api_key=secret_key)
    cfg = load_config(toml_path)
    assert cfg.db_path is not None and cfg.lock_path is not None
    # Make db_path a directory so serve_http binds+listens and emits YAW_LISTENING,
    # then uvicorn aborts lifespan.startup() in open_managed_db before serving /readyz.
    cfg.db_path.mkdir(parents=True)

    res = subprocess.run(
        [sys.executable, "-m", "yaw", "daemon", "start", "--config", str(toml_path), "--json"],
        check=False,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert res.returncode == 1
    assert res.stderr.lstrip().startswith("{")
    err_obj = json.loads(res.stderr)
    assert err_obj["error"].startswith("[NOT_READY]")
    assert "unable to open database file" in err_obj["error"]
    assert secret_key not in err_obj["error"]
    assert not control_token_path(cfg).exists()

    lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
    lock.acquire(timeout=0)
    lock.release()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", mcp_port))

    # Also verify /status RemoteDisconnected after /readyz 200 wraps into [NOT_READY] + rollback,
    # and main() handles http.client.HTTPException cleanly without an unhandled traceback.
    import yaw.cli as cli_mod

    ws2 = tmp_path / "status_reset"
    ws2.mkdir()
    toml2 = _write_toml(ws2, port=free_port(), http_port=free_port(), api_key=secret_key)
    cfg2 = load_config(toml2)
    assert cfg2.state_dir is not None
    state_dir2 = cfg2.state_dir
    state_dir2.mkdir(parents=True, exist_ok=True)
    rolled_back: list[bool] = []

    class _DummyProc:
        def poll(self) -> int:
            return 0

    monkeypatch.setattr(cli_mod, "_spawn_daemon_process", lambda _c, _p: (_DummyProc(), state_dir2 / "d.log"))
    monkeypatch.setattr(cli_mod, "_await_listening_sentinel", lambda _proc, _log: None)
    monkeypatch.setattr(cli_mod, "_rollback_started_daemon", lambda _c, _proc: rolled_back.append(True))

    def _status_reset(_cfg: YawConfig, _method: str, path: str, **_kwargs: Any) -> tuple[int, dict[str, Any]]:
        if path.startswith("/readyz"):
            return 200, {"status": "ready"}
        raise http.client.RemoteDisconnected(f"closed mid-status key={secret_key}")

    monkeypatch.setattr(cli_mod, "_http_json", _status_reset)
    assert cli_mod.main(["daemon", "start", "--config", str(toml2), "--json"]) == 1
    status_err = json.loads(capsys.readouterr().err)["error"]
    assert status_err.startswith("[NOT_READY]")
    assert "RemoteDisconnected" in status_err
    assert secret_key not in status_err
    assert rolled_back == [True]

    def _raise_http_exc(_cfg: YawConfig) -> dict[str, Any]:
        raise http.client.RemoteDisconnected(f"unexpected disconnect key={secret_key}")

    monkeypatch.setattr(cli_mod, "_daemon_status", _raise_http_exc)
    assert cli_mod.main(["daemon", "status", "--config", str(toml2), "--json"]) == 1
    direct_err = json.loads(capsys.readouterr().err)["error"]
    assert "unexpected disconnect" in direct_err
    assert secret_key not in direct_err


def test_cli_wait_handles_lock_release_and_entrypoint_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yaw.cli import (
        _close_process_wait_handle,
        _open_kqueue_wait_handle,
        _open_process_wait_handle,
        _probe_pid_exited,
        _wait_lock_release,
        _wait_process_handle,
        cli_entrypoint,
    )
    from yaw.core import YawRuntimeError

    assert _open_process_wait_handle(None) is None
    assert _open_process_wait_handle(0) is None
    assert _open_process_wait_handle(-1) is None
    _close_process_wait_handle(None)
    _close_process_wait_handle(("exited", 0))
    assert _wait_process_handle(None, timeout=0.01) is True
    assert _wait_process_handle(("exited", 0), timeout=0.01) is True

    if os.name == "nt":
        assert _open_kqueue_wait_handle(os.getpid()) is None

    assert _wait_process_handle(("pid", os.getpid()), timeout=0.05) is False
    assert _probe_pid_exited(os.getpid()) is False

    self_handle = _open_process_wait_handle(os.getpid())
    assert self_handle is not None
    _close_process_wait_handle(self_handle)

    with subprocess.Popen([sys.executable, "-c", "pass"]) as dead_proc:
        dead_pid = int(dead_proc.pid)
        dead_proc.wait(timeout=10)
    assert _wait_process_handle(("pid", dead_pid), timeout=0.05) is True
    assert _probe_pid_exited(dead_pid) is True
    _close_process_wait_handle(_open_process_wait_handle(dead_pid))
    assert _probe_pid_exited(999_999_999) is True
    assert _open_process_wait_handle(999_999_999) == ("exited", 0)

    lock_path = tmp_path / "held.lock"
    held = filelock.FileLock(str(lock_path), timeout=0)
    held.acquire()
    try:
        with pytest.raises(YawRuntimeError, match="Timed out waiting") as exc_lock:
            _wait_lock_release(lock_path, timeout=0.02)
        assert exc_lock.value.code == "BUSY"
    finally:
        held.release()

    acquired = threading.Event()

    def _hold_and_release() -> None:
        worker_lock = filelock.FileLock(str(lock_path), timeout=0)
        worker_lock.acquire()
        try:
            acquired.set()
            time.sleep(0.08)
        finally:
            worker_lock.release()

    t = threading.Thread(target=_hold_and_release, daemon=True)
    t.start()
    assert acquired.wait(timeout=2.0)
    _wait_lock_release(lock_path, timeout=2.0)
    t.join(timeout=2.0)

    # Verify in-process cli_entrypoint SIGINT handling (sets interrupted_signals + raises SystemExit(128+SIGINT))
    monkeypatch.setattr(sys, "argv", ["yaw", "config", "show"])
    monkeypatch.setattr("yaw.cli.main", lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(SystemExit) as exc_sig:
        cli_entrypoint()
    assert exc_sig.value.code == 128 + signal.SIGINT


def test_cli_daemon_stop_failure_paths_over_real_http_and_locks(tmp_path: Path) -> None:
    from yaw.cli import _daemon_stop
    from yaw.core import YawRuntimeError

    cfg_port = free_port()
    toml_path = _write_toml(tmp_path, port=free_port(), http_port=cfg_port)
    cfg = load_config(toml_path)
    assert cfg.lock_path is not None and cfg.state_dir is not None
    cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path = control_token_path(cfg)

    held = filelock.FileLock(str(cfg.lock_path), timeout=0)
    held.acquire()
    try:
        # 1. Missing control.token -> NOT_READY
        with pytest.raises(YawRuntimeError, match="control token not found") as exc_no_tok:
            _daemon_stop(cfg)
        assert exc_no_tok.value.code == "NOT_READY"

        # 2. Empty control.token -> CONSISTENCY_ERROR
        write_text_atomic(tok_path, "   ")
        with pytest.raises(YawRuntimeError, match="control token is empty") as exc_empty_tok:
            _daemon_stop(cfg)
        assert exc_empty_tok.value.code == "CONSISTENCY_ERROR"

        # 3. Valid token but nothing listening -> /status OSError -> NOT_READY
        write_text_atomic(tok_path, "valid-token-abc")
        with pytest.raises(YawRuntimeError, match="Failed to query daemon status") as exc_conn:
            _daemon_stop(cfg)
        assert exc_conn.value.code == "NOT_READY"

        # 4. Real ThreadingHTTPServer testing /status 500 and /_internal/stop 403, 500, socket drop, exit timeout
        mode: dict[str, Any] = {"status_code": 500, "stop_mode": "403", "pid": None}

        class _CtrlHandler(BaseHTTPRequestHandler):
            @override
            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                code = int(mode["status_code"])
                body = json.dumps({"pid": mode["pid"]}).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                stop_mode = mode["stop_mode"]
                if stop_mode == "drop":
                    self.connection.close()
                    return
                code = int(stop_mode)
                body = b"{}"
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        ctrl_srv = ThreadingHTTPServer(("127.0.0.1", 0), _CtrlHandler)
        threading.Thread(target=ctrl_srv.serve_forever, daemon=True).start()
        live_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            live_cfg = load_config(_write_toml(tmp_path / "live", port=free_port(), http_port=ctrl_srv.server_port))
            assert live_cfg.lock_path is not None
            live_cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
            live_tok = control_token_path(live_cfg)
            write_text_atomic(live_tok, "valid-token-abc")
            live_held = filelock.FileLock(str(live_cfg.lock_path), timeout=0)
            live_held.acquire()
            try:
                with pytest.raises(YawRuntimeError, match="HTTP 500") as exc_st_500:
                    _daemon_stop(live_cfg)
                assert exc_st_500.value.code == "NOT_READY"

                mode["status_code"] = 200
                mode["pid"] = int(live_proc.pid)

                mode["stop_mode"] = "403"
                with pytest.raises(YawRuntimeError, match="rejected control token") as exc_403:
                    _daemon_stop(live_cfg)
                assert exc_403.value.code == "CONSISTENCY_ERROR"

                mode["stop_mode"] = "500"
                with pytest.raises(YawRuntimeError, match="returned HTTP 500") as exc_500:
                    _daemon_stop(live_cfg)
                assert exc_500.value.code == "BUSY"

                mode["stop_mode"] = "drop"
                with pytest.raises(YawRuntimeError, match="Failed to send HTTP stop") as exc_drop:
                    _daemon_stop(live_cfg)
                assert exc_drop.value.code == "BUSY"

                mode["stop_mode"] = "200"
                with pytest.raises(YawRuntimeError, match="Timed out waiting for daemon process exit") as exc_timeout:
                    _daemon_stop(live_cfg)
                assert exc_timeout.value.code == "BUSY"
            finally:
                live_held.release()
        finally:
            if live_proc.poll() is None:
                live_proc.kill()
                live_proc.wait(timeout=5)
            ctrl_srv.shutdown()
            ctrl_srv.server_close()
    finally:
        held.release()


def test_cli_await_sentinel_rollback_and_readiness_edges(tmp_path: Path) -> None:
    from yaw.cli import (
        _await_daemon_ready,
        _await_listening_sentinel,
        _rollback_started_daemon,
        _startup_failure_detail,
    )
    from yaw.core import YawRuntimeError

    # 1. _await_listening_sentinel: early exit with [BUSY] vs generic stderr, and wait timeout kill
    err_log = tmp_path / "daemon.stderr.log"
    err_log.write_text("[BUSY] port already bound", encoding="utf-8")
    proc_busy = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    with pytest.raises(YawRuntimeError, match="port already bound") as exc_busy:
        _await_listening_sentinel(proc_busy, err_log)
    assert exc_busy.value.code == "BUSY"

    err_log.write_text("boom generic startup error", encoding="utf-8")
    proc_fail = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(2)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    with pytest.raises(YawRuntimeError, match="boom generic startup error") as exc_not_ready:
        _await_listening_sentinel(proc_fail, err_log)
    assert exc_not_ready.value.code == "NOT_READY"

    # 2. _rollback_started_daemon: exited proc early return, no-PID kill, and HTTP stop timeout kill
    cfg = load_config(_write_toml(tmp_path / "rb", port=free_port(), http_port=free_port(), api_key="rb-secret-77"))
    _rollback_started_daemon(cfg, proc_busy)

    proc_nopid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
    try:
        _rollback_started_daemon(cfg, proc_nopid)
        assert proc_nopid.poll() is not None
    finally:
        if proc_nopid.poll() is None:
            proc_nopid.kill()
            proc_nopid.wait(timeout=5)

    mode: dict[str, Any] = {"readyz": 503, "status": 500, "pid": None}

    class _EdgeHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path.startswith("/readyz"):
                code = int(mode["readyz"])
                body = json.dumps({"status": "ready" if code == 200 else "starting"}).encode("utf-8")
            else:
                code = int(mode["status"])
                body = json.dumps({"pid": mode["pid"]} if code == 200 else {}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    edge_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeHandler)
    threading.Thread(target=edge_srv.serve_forever, daemon=True).start()
    try:
        edge_cfg = load_config(
            _write_toml(tmp_path / "edge", port=free_port(), http_port=edge_srv.server_port, api_key="edge-secret-99")
        )
        assert edge_cfg.state_dir is not None
        edge_cfg.state_dir.mkdir(parents=True, exist_ok=True)
        write_text_atomic(control_token_path(edge_cfg), "edge-tok")

        # _startup_failure_detail falls back to redacted stderr_log when /status fails
        edge_log = edge_cfg.state_dir / "edge.stderr.log"
        edge_log.write_text("Crash with key=edge-secret-99", encoding="utf-8")
        detail = _startup_failure_detail(edge_cfg, edge_log)
        assert "edge-secret-99" not in detail and "[REDACTED]" in detail

        # _await_daemon_ready raises NOT_READY when /readyz returns 200 but /status returns 500
        mode["readyz"] = 200
        mode["status"] = 500
        with pytest.raises(YawRuntimeError, match="did not return a status payload") as exc_st:
            _await_daemon_ready(edge_cfg, edge_log)
        assert exc_st.value.code == "NOT_READY"

        # _rollback_started_daemon with live proc whose PID ignores HTTP stop -> timeout -> kill
        proc_ignore = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
        try:
            mode["status"] = 200
            mode["pid"] = int(proc_ignore.pid)
            _rollback_started_daemon(edge_cfg, proc_ignore)
            assert proc_ignore.poll() is not None
        finally:
            if proc_ignore.poll() is None:
                proc_ignore.kill()
                proc_ignore.wait(timeout=5)
    finally:
        edge_srv.shutdown()
        edge_srv.server_close()


def test_cli_recall_sparse_next_links_and_stale_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import asyncio

    import uvicorn

    from yaw.cli import main

    srv, _ = start_wire_replay_server()
    try:
        toml_path = _write_toml(tmp_path, port=srv.server_port, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
        cfg = load_config(toml_path)
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        src_file = cfg.corpus_root / "source.md"
        src_file.write_text(
            "# Source Hub\nSource Hub cites Target Node using quantumflux alpha orbital booster.\n",
            encoding="utf-8",
        )
        (cfg.corpus_root / "target.md").write_text(
            "# Target Node\nTarget Node tests quantumflux alpha orbital booster specification.\n",
            encoding="utf-8",
        )
        for k in range(4):
            (cfg.corpus_root / f"extra_{k}.md").write_text(
                f"# Extra {k}\nExtra {k} orbital booster calibration stage {k}.\n",
                encoding="utf-8",
            )

        with acquire_daemon_control(cfg) as (file_lock, token):
            loop_ready = threading.Event()
            stop_box: dict[str, Any] = {}

            def _serve_static_http() -> None:
                async def _run() -> None:
                    async with runtime_lifespan(
                        cfg,
                        live=False,
                        wait_for_ready=True,
                        embed_fn=DspyBatchEmbedder(cfg),
                        lm=None,
                        file_lock=file_lock,
                    ) as rt:
                        _, app = create_mcp_app(rt=rt, control_token=token)
                        uv_srv = uvicorn.Server(
                            uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error", lifespan="on")
                        )
                        stop_box["srv"] = uv_srv
                        loop_ready.set()
                        await uv_srv.serve()

                asyncio.run(_run())

            t_http = threading.Thread(target=_serve_static_http, daemon=True)
            t_http.start()
            try:
                assert loop_ready.wait(timeout=10.0)
                _wait_cli_daemon_ready(cfg.http_port)

                q = "orbital booster quantumflux alpha"
                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path), "--json"]) == 0
                rec_json = json.loads(capsys.readouterr().out)
                assert len(rec_json["next"]) == 3
                assert {"cite", "pmi"} <= {lnk["kind"] for lnk in rec_json["links"]}
                for item in rec_json["results"]:
                    assert "stale" not in item and "stale_on_disk" not in item
                    assert item["source"]["title"] in {"Source Hub", "Target Node", *(f"Extra {k}" for k in range(4))}

                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path)]) == 0
                rec_txt = capsys.readouterr().out
                assert "certainty: log_bf=" in rec_txt and "\nnext: " in rec_txt and "\nlinks: " in rec_txt
                assert "->" in rec_txt and '~pmi("' in rec_txt

                src_file.write_text("# Source Hub\nChanged on disk without reindexing.\n", encoding="utf-8")
                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path), "--json"]) == 0
                stale_json = json.loads(capsys.readouterr().out)
                src_hits = [r for r in stale_json["results"] if r["source"]["rel_posix_path"] == "source.md"]
                assert src_hits and src_hits[0].get("stale") is True and src_hits[0]["text"] == ""
                assert "stale_on_disk" not in src_hits[0]

                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path)]) == 0
                assert "[STALE ON DISK] source.md" in capsys.readouterr().out
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_optimize_dspy_stage_flag_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaw.optimize as opt_mod
    from yaw.cli import main

    toml_path = _write_toml(tmp_path, port=free_port())
    assert main(["optimize", "dspy", "--help"]) == 0
    assert "--stage" in capsys.readouterr().out
    assert main(["optimize", "dspy", "--stage", "invalid"]) == 2
    assert "invalid choice" in capsys.readouterr().err

    captured: list[dict[str, Any]] = []

    def fake_optimize_dspy(cfg: YawConfig, **kwargs: Any) -> dict[str, Any]:
        captured.append({"workspace_root": cfg.workspace_root, **kwargs})
        return {"stage": kwargs["stage"], "ok": True}

    monkeypatch.setattr(opt_mod, "optimize_dspy", fake_optimize_dspy)

    for argv_extra, expected_stage in (
        ([], "all"),
        (["--stage", "scout"], "scout"),
        (["--stage", "qa"], "qa"),
        (["--stage", "all"], "all"),
    ):
        assert main(["optimize", "dspy", "--config", str(toml_path), "--json", *argv_extra]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["stage"] == expected_stage
        assert captured[-1]["stage"] == expected_stage


def test_cli_lint_empty_clean_and_stale_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    srv, _ = start_wire_replay_server()
    try:
        unconfigured = tmp_path / "unconfigured"
        unconfigured.mkdir()
        toml_none = _write_toml(unconfigured, port=srv.server_port)
        assert main(["lint", "--config", str(toml_none), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

        ws = tmp_path / "wiki_ws"
        ws.mkdir()
        toml_wiki = _write_toml(
            ws, port=srv.server_port, wiki_root="wiki", chunk_size=400, chunk_overlap=0, min_chunk_size=10
        )
        cfg = load_config(toml_wiki)
        assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)

        alpha_path = cfg.corpus_root / "alpha.md"
        alpha_path.write_text("# Alpha Spec\nOrbital booster calibration note alpha_01.\n", encoding="utf-8")
        _index_corpus(cfg)

        with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
            idx = build_retrieval_index(conn, expected_embedding_model=cfg.embedding_model)
            alpha_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "alpha.md")
            ptr = fetch_chunk_pointers(conn, idx, [alpha_pos])[alpha_pos]
        write_wiki_card(
            cfg.wiki_root,
            slug="alpha-note",
            title="Alpha Note",
            body="Summary citing alpha.md.",
            sources=(
                WikiCardSource(
                    rel_path=ptr.rel_path, start_line=ptr.start_line, end_line=ptr.end_line, source_hash=ptr.source_hash
                ),
            ),
        )
        assert main(["lint", "--config", str(toml_wiki), "--json"]) == 0
        clean_rep = json.loads(capsys.readouterr().out)
        assert clean_rep["ok"] is True and clean_rep["cards_checked"] == 1 and clean_rep["stale_cards"] == []

        alpha_path.write_text("# Alpha Spec\nEdited on disk.\n", encoding="utf-8")
        assert main(["lint", "--config", str(toml_wiki), "--json"]) == 1
        stale_rep = json.loads(capsys.readouterr().out)
        assert stale_rep["ok"] is False and stale_rep["stale_cards"] == ["alpha-note.md"]
        assert any(issue["code"] == "STALE_SOURCE" for issue in stale_rep["issues"])
        assert main(["lint", "--config", str(toml_wiki)]) == 1
        assert "stale" in capsys.readouterr().out
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_version_flag_outputs_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "yaw 0.9.0"


def test_cli_init_autodetect_and_no_clobber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaw.cli as cli_mod
    from yaw.cli import main

    # 1. Offline fallback (no local endpoints, no OPENAI_API_KEY)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("YAW_API_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_DEFAULT_OLLAMA_URL", f"http://127.0.0.1:{free_port()}")
    monkeypatch.setattr(cli_mod, "_DEFAULT_LLAMACPP_URL", f"http://127.0.0.1:{free_port()}")

    ws_none = tmp_path / "ws_none"
    ws_none.mkdir()
    toml_none = ws_none / "yaw.toml"
    assert main(["init", "--config", str(toml_none), "--json"]) == 0
    out_none = json.loads(capsys.readouterr().out)
    assert out_none["detected"] == "none"
    assert (ws_none / "corpus").is_dir()
    assert (ws_none / ".yaw" / "raw").is_dir()
    assert (ws_none / ".yaw" / "wiki").is_dir()
    assert load_config(toml_none).base_url.endswith(":8888/v1") or load_config(toml_none).base_url.endswith("/v1")

    # Existing yaw.toml is not clobbered unless --force
    toml_none.write_text("# sentinel\n[runtime]\nhttp_port = 13399\n", encoding="utf-8")
    assert main(["init", "--config", str(toml_none), "--json"]) == 1
    assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
    assert "# sentinel" in toml_none.read_text(encoding="utf-8")

    assert main(["init", "--force", "--config", str(toml_none), "--json"]) == 0
    out_forced = json.loads(capsys.readouterr().out)
    assert out_forced["overwritten"] is True
    assert load_config(toml_none).http_port == 13306

    # Dogfooding workspace root (`--corpus .`) works and invalid `--corpus` mutates nothing on disk
    ws_dot = tmp_path / "ws_dot"
    ws_dot.mkdir()
    toml_dot = ws_dot / "yaw.toml"
    assert main(["init", "--config", str(toml_dot), "--corpus", ".", "--json"]) == 0
    out_dot = json.loads(capsys.readouterr().out)
    assert Path(out_dot["corpus_root"]) == ws_dot.resolve()
    assert Path(out_dot["wiki_root"]) == (ws_dot / ".yaw" / "wiki").resolve()
    assert Path(out_dot["raw_root"]) == (ws_dot / ".yaw" / "raw").resolve()
    assert load_config(toml_dot).corpus_root == ws_dot.resolve()

    ws_bad = tmp_path / "ws_bad"
    ws_bad.mkdir()
    toml_bad = ws_bad / "yaw.toml"
    assert main(["init", "--config", str(toml_bad), "--corpus", ".yaw", "--json"]) == 1
    assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
    assert not toml_bad.exists() and not (ws_bad / ".yaw").exists()

    # 2. OPENAI_API_KEY detection never writes the secret into yaw.toml
    monkeypatch.setenv("OPENAI_API_KEY", "sk-init-secret-999999")
    ws_openai = tmp_path / "ws_openai"
    ws_openai.mkdir()
    toml_openai = ws_openai / "yaw.toml"
    assert main(["init", "--config", str(toml_openai), "--json"]) == 0
    out_openai = json.loads(capsys.readouterr().out)
    assert out_openai["detected"] == "openai"
    assert out_openai["base_url"] == "https://api.openai.com/v1"
    assert "sk-init-secret-999999" not in toml_openai.read_text(encoding="utf-8")

    # 3. Reachable Ollama /api/tags detection
    class _OllamaHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            body = json.dumps({"models": [{"name": "nomic-embed-text"}, {"name": "qwen3:4b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ol_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaHandler)
    threading.Thread(target=ol_srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(cli_mod, "_DEFAULT_OLLAMA_URL", f"http://127.0.0.1:{ol_srv.server_port}")
        ws_ol = tmp_path / "ws_ol"
        ws_ol.mkdir()
        toml_ol = ws_ol / "yaw.toml"
        assert main(["init", "--config", str(toml_ol), "--json"]) == 0
        out_ol = json.loads(capsys.readouterr().out)
        assert out_ol["detected"] == "ollama"
        assert out_ol["embedding_model"] == "nomic-embed-text"
        assert out_ol["qa_model"] == "qwen3:4b"
    finally:
        ol_srv.shutdown()
        ol_srv.server_close()


def test_cli_doctor_checks_all_surfaces(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import asyncio

    import uvicorn

    from yaw.cli import main

    # 1. Offline failure reports all 5 named checks with ok=False and exit 1
    offline_toml = _write_toml(tmp_path / "offline", port=free_port(), http_port=free_port())
    assert main(["doctor", "--config", str(offline_toml), "--json"]) == 1
    doc_fail = json.loads(capsys.readouterr().out)
    assert doc_fail["ok"] is False
    assert [c["name"] for c in doc_fail["checks"]] == ["inference", "embeddings", "sqlite", "daemon", "mcp"]
    assert not doc_fail["checks"][0]["ok"]
    assert not doc_fail["checks"][3]["ok"]

    # 2. Live inference + WAL SQLite + live daemon + MCP initialize -> exit 0
    srv, _ = start_wire_replay_server()
    try:
        ws = tmp_path / "live_doc"
        ws.mkdir()
        toml_live = _write_toml(ws, port=srv.server_port)
        cfg = load_config(toml_live)
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "apollo.md").write_text("# Apollo 11\nOrbital booster valve.\n", encoding="utf-8")

        with acquire_daemon_control(cfg) as (file_lock, token):
            loop_ready = threading.Event()
            stop_box: dict[str, Any] = {}

            def _serve() -> None:
                async def _run() -> None:
                    async with runtime_lifespan(
                        cfg,
                        live=False,
                        wait_for_ready=True,
                        embed_fn=DspyBatchEmbedder(cfg),
                        lm=None,
                        file_lock=file_lock,
                    ) as rt:
                        _, app = create_mcp_app(rt=rt, control_token=token)
                        uv_srv = uvicorn.Server(
                            uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error", lifespan="on")
                        )
                        stop_box["srv"] = uv_srv
                        loop_ready.set()
                        await uv_srv.serve()

                asyncio.run(_run())

            t_http = threading.Thread(target=_serve, daemon=True)
            t_http.start()
            try:
                assert loop_ready.wait(timeout=10.0)
                _wait_cli_daemon_ready(cfg.http_port)
                assert main(["doctor", "--config", str(toml_live), "--json"]) == 0
                doc_ok = json.loads(capsys.readouterr().out)
                assert doc_ok["ok"] is True
                by_name = {c["name"]: c for c in doc_ok["checks"]}
                assert all(c["ok"] for c in by_name.values())
                assert by_name["embeddings"]["dim"] == 16
                assert by_name["sqlite"]["journal_mode"] == "wal"
                assert by_name["mcp"]["http_status"] == 200
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_hooks_install_targets_dry_run_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import yaw.cli as cli_mod
    from yaw.cli import main

    toml_path = _write_toml(tmp_path / "ws", port=free_port(), http_port=14444)
    hook_cmd = "yaw hooks run"

    for target in ("claude-code", "cursor", "codex", "opencode", "generic"):
        dry_out = tmp_path / "dry" / f"{target}.json"
        assert (
            main(
                [
                    "hooks",
                    "install",
                    "--target",
                    target,
                    "--output",
                    str(dry_out),
                    "--dry-run",
                    "--config",
                    str(toml_path),
                    "--json",
                ]
            )
            == 0
        )
        dry_payload = json.loads(capsys.readouterr().out)
        assert dry_payload["dry_run"] is True and dry_payload["written"] is False
        assert dry_payload["hook_command"] == hook_cmd
        assert not dry_out.exists()
        assert hook_cmd in json.dumps(dry_payload["manifest"])

        real_out = tmp_path / "out" / f"{target}.json"
        assert (
            main(
                [
                    "hooks",
                    "install",
                    "--target",
                    target,
                    "--output",
                    str(real_out),
                    "--config",
                    str(toml_path),
                    "--json",
                ]
            )
            == 0
        )
        real_payload = json.loads(capsys.readouterr().out)
        assert real_payload["written"] is True and real_out.is_file()
        assert real_payload["hook_command"] == hook_cmd
        assert hook_cmd in real_out.read_text(encoding="utf-8")

    # Default output under workspace_root preserves existing keys in .claude/settings.json
    claude_settings = tmp_path / "ws" / ".claude" / "settings.json"
    claude_settings.parent.mkdir(parents=True, exist_ok=True)
    claude_settings.write_text(json.dumps({"permissions": {"allow": ["Read"]}}), encoding="utf-8")
    assert main(["hooks", "install", "--target", "claude-code", "--config", str(toml_path)]) == 0
    _ = capsys.readouterr()
    merged = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert merged["permissions"] == {"allow": ["Read"]}
    assert "UserPromptSubmit" in merged["hooks"]

    # Raw auth_token (without Bearer prefix) is redacted in status payloads and startup failure details
    raw_auth = "raw-cli-auth-token-987654"
    auth_cfg = YawConfig(workspace_root=tmp_path / "auth_ws", api_key="cli-api-secret-111", auth_token=raw_auth)
    status_res = cli_mod._redact_status_payload(
        {"lifecycle": "error", "last_error": f"Failed using {raw_auth} and {auth_cfg.api_key}"},
        auth_cfg.api_key,
        auth_cfg.auth_token,
    )
    assert status_res["last_error"] is not None
    assert raw_auth not in status_res["last_error"]
    assert auth_cfg.api_key not in status_res["last_error"]

    stderr_log = tmp_path / "startup.stderr.log"
    stderr_log.write_text(f"Startup crashed near {raw_auth}", encoding="utf-8")
    startup_detail = cli_mod._startup_failure_detail(
        auth_cfg, stderr_log, RuntimeError(f"probe failed with {raw_auth}")
    )
    assert raw_auth not in startup_detail
    assert "[REDACTED]" in startup_detail


def test_cli_lint_heal_and_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio
    import importlib.util

    import uvicorn

    from yaw.cli import main
    from yaw.wiki import create_lm

    def _chat_resp(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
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

    srv, _ = start_wire_replay_server(chat_responder=_chat_resp)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        toml_path = _write_toml(
            ws, port=srv.server_port, wiki_root=".yaw/wiki", chunk_size=400, chunk_overlap=0, min_chunk_size=10
        )
        set_res = main(["config", "set", "paths.raw_root", ".yaw/raw", "--config", str(toml_path)])
        assert set_res == 0
        _ = capsys.readouterr()
        cfg = load_config(toml_path)
        assert (
            cfg.corpus_root is not None
            and cfg.wiki_root is not None
            and cfg.raw_root is not None
            and cfg.db_path is not None
        )
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        cfg.raw_root.mkdir(parents=True)

        # 1. yaw ingest: Markdown, HTML, HTTP URL, and PDF guard
        src_md = tmp_path / "article.md"
        src_md.write_text("# Orbital Notes\nCryo valve pressure stays nominal.\n", encoding="utf-8")
        assert main(["ingest", str(src_md), "--config", str(toml_path), "--json"]) == 0
        md_res = json.loads(capsys.readouterr().out)
        assert md_res["watched"] is True
        md_target = Path(md_res["path"])
        assert md_target.parent == cfg.raw_root and md_target.name == "article.md"
        md_text = md_target.read_text(encoding="utf-8")
        assert "> Source:" in md_text and "> SHA-256:" in md_text and "Cryo valve pressure" in md_text

        src_html = tmp_path / "spec.html"
        src_html.write_text(
            "<html><head><title>Valve &amp; Spec</title><style>body{color:red}</style></head>"
            "<body><h1>Heading One</h1><p>First &amp; second paragraph.</p>"
            "<script>alert('ignore')</script><ul><li>Item A</li></ul></body></html>",
            encoding="utf-8",
        )
        assert main(["ingest", str(src_html), "--slug", "custom-spec", "--config", str(toml_path), "--json"]) == 0
        html_res = json.loads(capsys.readouterr().out)
        html_text = Path(html_res["path"]).read_text(encoding="utf-8")
        assert html_res["title"] == "Valve & Spec"
        assert "First & second paragraph." in html_text
        assert "alert('ignore')" not in html_text and "color:red" not in html_text

        class _DocHandler(BaseHTTPRequestHandler):
            @override
            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                raw = b"<html><title>Remote Doc</title><body><p>Remote booster telemetry.</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        doc_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DocHandler)
        threading.Thread(target=doc_srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{doc_srv.server_port}/notes/booster.html"
            assert main(["ingest", url, "--config", str(toml_path), "--json"]) == 0
            url_res = json.loads(capsys.readouterr().out)
            url_text = Path(url_res["path"]).read_text(encoding="utf-8")
            assert f"> Source: {url}" in url_text and "Remote booster telemetry." in url_text
        finally:
            doc_srv.shutdown()
            doc_srv.server_close()

        src_pdf = tmp_path / "manual.pdf"
        src_pdf.write_bytes(b"%PDF-1.4\n")
        orig_find_spec = importlib.util.find_spec

        def _no_pypdf(name: str, package: str | None = None) -> Any:
            if name == "pypdf":
                return None
            return orig_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _no_pypdf)
        assert main(["ingest", str(src_pdf), "--config", str(toml_path), "--json"]) == 1
        assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
        monkeypatch.undo()

        # 2. yaw lint --heal requires daemon when stopped and delegates to /_internal/heal when running
        alpha = cfg.corpus_root / "alpha.md"
        alpha.write_text("# Alpha Spec\nOrbital booster calibration note.\n", encoding="utf-8")
        _index_corpus(cfg)
        with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
            idx = build_retrieval_index(conn, expected_embedding_model=cfg.embedding_model)
            alpha_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "alpha.md")
            ptr = fetch_chunk_pointers(conn, idx, [alpha_pos])[alpha_pos]
        write_wiki_card(
            cfg.wiki_root,
            slug="alpha-note",
            title="Alpha Note",
            body="Summary citing alpha.md.",
            sources=(
                WikiCardSource(
                    rel_path=ptr.rel_path, start_line=ptr.start_line, end_line=ptr.end_line, source_hash=ptr.source_hash
                ),
            ),
        )
        alpha.write_text("# Alpha Spec\nDrifted on disk.\n", encoding="utf-8")

        assert main(["lint", "--heal", "--config", str(toml_path), "--json"]) == 1
        assert "[NOT_READY]" in json.loads(capsys.readouterr().err)["error"]

        with acquire_daemon_control(cfg) as (file_lock, token):
            loop_ready = threading.Event()
            stop_box: dict[str, Any] = {}

            def _serve() -> None:
                async def _run() -> None:
                    async with runtime_lifespan(
                        cfg,
                        live=True,
                        wait_for_ready=True,
                        embed_fn=DspyBatchEmbedder(cfg),
                        lm=create_lm(cfg),
                        file_lock=file_lock,
                    ) as rt:
                        _, app = create_mcp_app(rt=rt, control_token=token)
                        uv_srv = uvicorn.Server(
                            uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error", lifespan="on")
                        )
                        stop_box["srv"] = uv_srv
                        loop_ready.set()
                        await uv_srv.serve()

                asyncio.run(_run())

            t_http = threading.Thread(target=_serve, daemon=True)
            t_http.start()
            try:
                assert loop_ready.wait(timeout=10.0)
                _wait_cli_daemon_ready(cfg.http_port)
                assert main(["lint", "--heal", "--max-cards", "2", "--config", str(toml_path), "--json"]) == 0
                heal_out = json.loads(capsys.readouterr().out)
                assert "alpha-note.md" in heal_out["stale_cards"]
                assert "alpha-note.md" in heal_out["queued"]
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_ingest_warns_when_raw_root_unset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    ws = tmp_path / "ws_no_raw"
    ws.mkdir()
    toml_path = _write_toml(ws, port=19999)
    src = tmp_path / "note.md"
    src.write_text("# Unwatched Note\nPlain text.\n", encoding="utf-8")
    assert main(["ingest", str(src), "--config", str(toml_path)]) == 0
    out_txt = capsys.readouterr().out
    assert "Warning: paths.raw_root is not configured" in out_txt
    assert main(["ingest", str(src), "--config", str(toml_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["watched"] is False
