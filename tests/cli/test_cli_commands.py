"""Unmocked integration tests for yaw CLI commands, QA, GEPA, init, doctor, and hooks."""

from __future__ import annotations

import contextlib
import json
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import filelock
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str

from tests.cli.cli_support import _http_post_stop, _prepare_sample_bundle, _wait_cli_daemon_ready, _write_toml
from tests.wire_replay import free_port, start_wire_replay_server, tool_reply
from yaw.core import YawConfig, load_config, write_text_atomic
from yaw.mcp_server import create_mcp_app, serve_http
from yaw.pipeline import OpenAIBatchEmbedder
from yaw.qa import build_qa_agent
from yaw.retrieval import build_retrieval_index, open_readonly_db
from yaw.runtime import acquire_daemon_control, control_token_path, runtime_lifespan

_CID_IN_TEXT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def test_cli_module_import_skips_optimize_datasets_and_optuna() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, yaw.cli; "
                "assert 'yaw.mcp_server' not in sys.modules; "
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


def test_cli_optimize_dspy_and_rejects_optuna(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cli_sample_bundle: Path
) -> None:
    from yaw.cli import main

    assert main(["optimize", "--help"]) == 0
    help_out = capsys.readouterr().out
    assert "{dspy}" in help_out
    assert "optuna" not in help_out

    assert main(["optimize", "optuna"]) == 2
    assert "invalid choice" in capsys.readouterr().err

    bundle = cli_sample_bundle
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
        if not payload.get("tools") or "Provide the new instructions within" in blob:
            return 200, "```\nUse search_passages concisely.\n```"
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
        disk_audit = json.loads(program.with_name("dspy_gepa_audit.json").read_text(encoding="utf-8"))
        assert disk_audit == dspy_res
        assert isinstance(dspy_res.get("failure_traces"), list) and len(dspy_res["failure_traces"]) >= 1
        for ftrace in dspy_res["failure_traces"]:
            assert {"query", "abstain_reason", "pass2_delta_r5", "kb_cost", "missing_gold_docs"} <= set(ftrace)
            assert isinstance(ftrace["query"], str)
            assert isinstance(ftrace["kb_cost"], (int, float))
            assert isinstance(ftrace["missing_gold_docs"], list)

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
def test_cli_optimizer_interrupt_during_provider_request(tmp_path: Path, force: bool, cli_sample_bundle: Path) -> None:
    requested, release = threading.Event(), threading.Event()

    def stalled_chat(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        requested.set()
        assert release.wait(timeout=60)
        return 200, tool_reply("Finish", [{"name": "finish", "args": {"answer": "Neil Armstrong"}}])

    srv, _ = start_wire_replay_server(chat_responder=stalled_chat)
    toml_path = _write_toml(tmp_path, port=srv.server_port)
    bundle = cli_sample_bundle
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


def test_cli_version_flag_outputs_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "yaw 1.0.0"


def test_cli_init_autodetect_and_no_clobber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaw.cli.commands as cli_commands
    from yaw.cli import main

    probe_state = {"mode": "down"}

    class _ProbeHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            if probe_state["mode"] == "ollama" and self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "nomic-embed-text"}, {"name": "qwen3:4b"}]}).encode("utf-8")
                self.send_response(200)
            else:
                body = b"{}"
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    probe_srv = ThreadingHTTPServer(("127.0.0.1", 0), _ProbeHandler)
    threading.Thread(target=probe_srv.serve_forever, daemon=True).start()
    try:
        # 1. Offline fallback (no reachable inference, no OPENAI_API_KEY; real closed port on llamacpp once)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("YAW_API_KEY", raising=False)
        probe_url = f"http://127.0.0.1:{probe_srv.server_port}"
        monkeypatch.setattr(cli_commands, "DEFAULT_OLLAMA_URL", probe_url)
        monkeypatch.setattr(cli_commands, "DEFAULT_LLAMACPP_URL", f"http://127.0.0.1:{free_port()}")

        ws_none = tmp_path / "ws_none"
        ws_none.mkdir()
        toml_none = ws_none / "yaw.toml"
        assert main(["init", "--config", str(toml_none), "--json"]) == 0
        out_none = json.loads(capsys.readouterr().out)
        assert out_none["detected"] == "none"
        assert (ws_none / "corpus").is_dir()
        assert (ws_none / ".yaw" / "raw").is_dir()
        assert (ws_none / ".yaw" / "wiki").is_dir()
        assert (ws_none / ".yaw" / ".gitignore").read_text(encoding="utf-8") == "*\n"
        git_bin = shutil.which("git")
        assert git_bin is not None
        subprocess.run([git_bin, "init", str(ws_none)], check=True, capture_output=True)
        chk = subprocess.run(
            [git_bin, "-C", str(ws_none), "check-ignore", "-q", ".yaw/raw/sessions/test.md"],
            check=False,
            capture_output=True,
        )
        assert chk.returncode == 0
        assert load_config(toml_none).base_url.endswith("/v1")

        # Point closed llamacpp probe to fast loopback 404 server for remaining non-refusal checks
        monkeypatch.setattr(cli_commands, "DEFAULT_LLAMACPP_URL", probe_url)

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
        probe_state["mode"] = "ollama"
        ws_ol = tmp_path / "ws_ol"
        ws_ol.mkdir()
        toml_ol = ws_ol / "yaw.toml"
        assert main(["init", "--config", str(toml_ol), "--json"]) == 0
        out_ol = json.loads(capsys.readouterr().out)
        assert out_ol["detected"] == "ollama"
        assert out_ol["embedding_model"] == "nomic-embed-text"
        assert out_ol["qa_model"] == "qwen3:4b"
    finally:
        probe_srv.shutdown()
        probe_srv.server_close()


def test_cli_doctor_checks_all_surfaces(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import asyncio

    import uvicorn

    from yaw.cli import main

    # 1. Offline/unhealthy failure reports all 5 named checks with ok=False and exit 1
    class _Fail503Handler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            self.send_response(503)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.do_GET()

    fail_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fail503Handler)
    threading.Thread(target=fail_srv.serve_forever, daemon=True).start()
    try:
        offline_toml = _write_toml(tmp_path / "offline", port=fail_srv.server_port, http_port=free_port())
        assert main(["doctor", "--config", str(offline_toml), "--json"]) == 1
        doc_fail = json.loads(capsys.readouterr().out)
        assert doc_fail["ok"] is False
        assert [c["name"] for c in doc_fail["checks"]] == ["inference", "embeddings", "sqlite", "daemon", "mcp"]
        assert not doc_fail["checks"][0]["ok"]
        assert not doc_fail["checks"][3]["ok"]
    finally:
        fail_srv.shutdown()
        fail_srv.server_close()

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
                        embed_fn=OpenAIBatchEmbedder(cfg),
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
    from yaw.cli import main
    from yaw.cli.daemon import redact_status_payload, startup_failure_detail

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
    status_res = redact_status_payload(
        {"lifecycle": "error", "last_error": f"Failed using {raw_auth} and {auth_cfg.api_key}"},
        auth_cfg.api_key,
        auth_cfg.auth_token,
    )
    assert status_res["last_error"] is not None
    assert raw_auth not in status_res["last_error"]
    assert auth_cfg.api_key not in status_res["last_error"]

    stderr_log = tmp_path / "startup.stderr.log"
    stderr_log.write_text(f"Startup crashed near {raw_auth}", encoding="utf-8")
    startup_detail = startup_failure_detail(auth_cfg, stderr_log, RuntimeError(f"probe failed with {raw_auth}"))
    assert raw_auth not in startup_detail
    assert "[REDACTED]" in startup_detail

    # Non-loopback non-wildcard http_host with allowed_hosts uses allowed_hosts[0] for mcp_url
    nlb_ws = tmp_path / "nlb_hooks"
    nlb_ws.mkdir()
    nlb_toml = nlb_ws / "yaw.toml"
    nlb_toml.write_text(
        '[paths]\ncorpus_root = "corpus"\n\n[runtime]\nhttp_host = "10.0.0.5"\nhttp_port = 13306\n'
        'allowed_hosts = ["yaw.internal:14444"]\nauth_token = "tok"\n',
        encoding="utf-8",
    )
    assert main(["hooks", "install", "--target", "codex", "--dry-run", "--config", str(nlb_toml), "--json"]) == 0
    nlb_payload = json.loads(capsys.readouterr().out)
    assert nlb_payload["mcp_url"] == "http://yaw.internal:14444/mcp"
    assert nlb_payload["manifest"]["mcpServers"]["yaw"]["url"] == "http://yaw.internal:14444/mcp"


def test_cli_consolidate_daemon_contract_and_live_http(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import asyncio
    import http.client

    import uvicorn

    from yaw.cli import main
    from yaw.wiki import create_lm

    def _consolidate_chat(_turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cids = [int(m.group(1)) for m in _CID_IN_TEXT_RE.finditer(json.dumps(payload.get("messages", [])))]
        assert len(cids) >= 2
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "cli-pmi-bridge",
                        "pref_label": "Cryogenic Manifold Bridge",
                        "scope": "Connects cryo tank and beta valve.",
                        "alt_labels": "cryo manifold",
                        "kind": "synthesis",
                        "body": f"Bridge [chunk_id={cids[0]}] and [chunk_id={cids[1]}].",
                    },
                }
            ],
        )

    srv, _ = start_wire_replay_server(chat_responder=_consolidate_chat)
    try:
        ws = tmp_path / "cli_consolidate"
        ws.mkdir()
        toml_path = _write_toml(ws, port=srv.server_port, wiki_root=".yaw/wiki")
        cfg = load_config(toml_path)
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha.md").write_text(
            "# Alpha Cryo\nCryogenic manifold purge telemetry.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta.md").write_text("# Beta Valve\nCryogenic manifold exhaust sensor.\n", encoding="utf-8")
        for idx in range(3):
            (cfg.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive {idx}\nGeology basalt survey {idx}.\n", encoding="utf-8"
            )

        # Fail fast on invalid input and stopped daemon ([NOT_READY])
        assert main(["consolidate", "--max-cards", "0", "--config", str(toml_path), "--json"]) == 1
        assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
        assert main(["consolidate", "--config", str(toml_path), "--json"]) == 1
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
                        embed_fn=OpenAIBatchEmbedder(cfg),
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

                # Unauthenticated /_internal/consolidate rejects with 403; bad inputs reject with 400
                conn = http.client.HTTPConnection("127.0.0.1", cfg.http_port, timeout=5.0)
                try:
                    conn.request(
                        "POST", "/_internal/consolidate", body=b"{}", headers={"Content-Type": "application/json"}
                    )
                    r403 = conn.getresponse()
                    r403.read()
                    assert r403.status == 403
                    for bad_body in (b'{"max_cards": 0}', b'{"apply": "yes"}'):
                        conn.request(
                            "POST",
                            "/_internal/consolidate",
                            body=bad_body,
                            headers={"Content-Type": "application/json", "X-Yaw-Control-Token": token},
                        )
                        r400 = conn.getresponse()
                        r400.read()
                        assert r400.status == 400
                finally:
                    conn.close()

                # Dry-run CLI (text + JSON)
                assert main(["consolidate", "--config", str(toml_path)]) == 0
                txt_out = capsys.readouterr().out
                assert "consolidate (dry-run):" in txt_out and "alpha.md <-> beta.md" in txt_out

                assert main(["consolidate", "--max-cards", "2", "--config", str(toml_path), "--json"]) == 0
                dry_json = json.loads(capsys.readouterr().out)
                assert dry_json["apply"] is False and dry_json["queued"] == []
                assert len(dry_json["blindspots"]) == 1
                assert dry_json["blindspots"][0]["doc_a"] == "alpha.md"

                # Apply mode queues consolidation item cleanly
                assert main(["consolidate", "--apply", "--max-cards", "2", "--config", str(toml_path), "--json"]) == 0
                apply_json = json.loads(capsys.readouterr().out)
                assert apply_json["apply"] is True
                assert apply_json["queued"] == ["alpha.md <-> beta.md"]
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()
