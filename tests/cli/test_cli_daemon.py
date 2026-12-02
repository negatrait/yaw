"""Unmocked integration tests for yaw daemon lifecycle, wait handles, and HTTP transport."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import filelock
import pytest

from tests.cli.cli_support import _clone_cli_alpha_snapshot, _http_post_stop, _readyz_get, _write_toml
from tests.wire_replay import free_port, start_wire_replay_server
from yaw.core import YawConfig, load_config, write_text_atomic
from yaw.runtime import control_token_path

_CID_IN_TEXT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def _http_get_json(port: int, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}", "Connection": "close"})
        resp = conn.getresponse()
        return int(resp.status), json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_cli_recall_and_daemon_status_strict_readonly_zero_write_locks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cli_alpha_snapshot: Path
) -> None:
    from yaw.cli import main

    srv, counts = start_wire_replay_server()
    try:
        uninit_toml = _write_toml(tmp_path / "corrupt_ws", port=srv.server_port, api_key="secret-readonly-key-321")
        uninit_cfg = load_config(uninit_toml)
        assert uninit_cfg.corpus_root and uninit_cfg.db_path
        uninit_cfg.corpus_root.mkdir(parents=True, exist_ok=True)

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
        write_text_atomic(uninit_cfg.db_path, "not-a-sqlite-file")
        for stopped_argv in (
            ["recall", "anything", "--config", str(uninit_toml)],
            ["qa", "Anything?", "--config", str(uninit_toml)],
        ):
            t0 = time.monotonic()
            assert main(stopped_argv) == 1
            assert time.monotonic() - t0 < 0.5
            assert "[NOT_READY]" in capsys.readouterr().err
        uninit_cfg.db_path.unlink()
        assert counts["embeddings"] == 0 and counts["chat"] == 0

        # Clone pre-indexed corpus so daemon status reports real chunk count when stopped without cold re-indexing
        toml_path = _clone_cli_alpha_snapshot(
            cli_alpha_snapshot, tmp_path / "pop_ws", port=srv.server_port, api_key="secret-readonly-key-321"
        )
        cfg = load_config(toml_path)
        assert cfg.lock_path and cfg.status_path and cfg.db_path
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


def _patch_fast_daemon_child(monkeypatch: pytest.MonkeyPatch, cli_daemon: Any, cfg: YawConfig, script: str) -> None:
    assert cfg.state_dir is not None and cfg.lock_path is not None
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.state_dir / "daemon.stderr.log"
    child_env = {
        **os.environ,
        "YAW_TEST_PORT": str(cfg.http_port),
        "YAW_TEST_LOCK": str(cfg.lock_path),
        "YAW_TEST_TOK": str(control_token_path(cfg)),
    }

    def _spawn(_cfg: YawConfig, _config_path: Path | None) -> tuple[subprocess.Popen[str], Path]:
        log_f = log_path.open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=log_f,
                stdin=subprocess.DEVNULL,
                text=True,
                env=child_env,
            )
        finally:
            log_f.close()
        return proc, log_path

    monkeypatch.setattr(cli_daemon, "spawn_daemon_process", _spawn)


def test_cli_daemon_start_503_rollback_stops_child_and_releases_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaw.cli.daemon as cli_daemon
    from yaw.cli import main

    mcp_port = free_port()
    toml_path = _write_toml(tmp_path, port=free_port(), http_port=mcp_port)
    cfg = load_config(toml_path)
    assert cfg.lock_path is not None

    child_script = (
        "import http.server, json, os, pathlib, sys, filelock\n"
        "port = int(os.environ['YAW_TEST_PORT'])\n"
        "lock = filelock.FileLock(os.environ['YAW_TEST_LOCK'], timeout=0)\n"
        "lock.acquire()\n"
        "tok_p = pathlib.Path(os.environ['YAW_TEST_TOK'])\n"
        "tok_p.write_text('test-ctrl-tok', encoding='ascii')\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        code, payload = (\n"
        "            (200, {'pid': os.getpid()}) if self.path == '/status' else (503, {'status': 'error'})\n"
        "        )\n"
        "        b = json.dumps(payload).encode()\n"
        "        self.send_response(code)\n"
        "        self.send_header('Content-Length', str(len(b)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b)\n"
        "    def do_POST(self):\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Length', '2')\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "        srv.shutdown()\n"
        "srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)\n"
        "sys.stdout.write('YAW_LISTENING\\n'); sys.stdout.flush()\n"
        "try:\n"
        "    srv.serve_forever()\n"
        "finally:\n"
        "    srv.server_close()\n"
        "    tok_p.unlink(missing_ok=True)\n"
        "    lock.release()\n"
    )
    _patch_fast_daemon_child(monkeypatch, cli_daemon, cfg, child_script)

    assert main(["daemon", "start", "--config", str(toml_path), "--json"]) == 1
    err_obj = json.loads(capsys.readouterr().err)
    assert "NOT_READY" in err_obj["error"]
    assert not control_token_path(cfg).exists()

    # Rollback must have cleanly shut down the child, freeing both yaw.db.lock and TCP bind
    lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
    lock.acquire(timeout=0)
    lock.release()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", mcp_port))


def test_cli_daemon_start_lifespan_http_reset_wraps_not_ready_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaw.cli.app as cli_app
    import yaw.cli.daemon as cli_daemon
    import yaw.cli.http_client as cli_http
    from yaw.cli import main

    secret_key = "super-secret-startup-reset-key"
    mcp_port = free_port()
    toml_path = _write_toml(tmp_path, port=free_port(), http_port=mcp_port, api_key=secret_key)
    cfg = load_config(toml_path)
    assert cfg.db_path is not None and cfg.lock_path is not None

    crash_script = (
        "import os, socket, sys\n"
        "s = socket.socket(); s.bind(('127.0.0.1', int(os.environ['YAW_TEST_PORT']))); s.listen(1)\n"
        "sys.stdout.write('YAW_LISTENING\\n'); sys.stdout.flush()\n"
        "s.close()\n"
        f"sys.stderr.write('unable to open database file key={secret_key}\\n'); sys.stderr.flush()\n"
        "sys.exit(1)\n"
    )
    _patch_fast_daemon_child(monkeypatch, cli_daemon, cfg, crash_script)

    assert main(["daemon", "start", "--config", str(toml_path), "--json"]) == 1
    raw_err = capsys.readouterr().err
    assert raw_err.lstrip().startswith("{")
    err_obj = json.loads(raw_err)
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

    monkeypatch.setattr(cli_daemon, "spawn_daemon_process", lambda _c, _p: (_DummyProc(), state_dir2 / "d.log"))
    monkeypatch.setattr(cli_daemon, "await_listening_sentinel", lambda _proc, _log: None)
    monkeypatch.setattr(cli_daemon, "rollback_started_daemon", lambda _c, _proc: rolled_back.append(True))

    def _status_reset(_cfg: YawConfig, _method: str, path: str, **_kwargs: Any) -> tuple[int, dict[str, Any]]:
        if path.startswith("/readyz"):
            return 200, {"status": "ready"}
        raise http.client.RemoteDisconnected(f"closed mid-status key={secret_key}")

    monkeypatch.setattr(cli_daemon, "http_json", _status_reset)
    monkeypatch.setattr(cli_http, "http_json", _status_reset)
    assert cli_app.main(["daemon", "start", "--config", str(toml2), "--json"]) == 1
    status_err = json.loads(capsys.readouterr().err)["error"]
    assert status_err.startswith("[NOT_READY]")
    assert "RemoteDisconnected" in status_err
    assert secret_key not in status_err
    assert rolled_back == [True]

    def _raise_http_exc(_cfg: YawConfig) -> dict[str, Any]:
        raise http.client.RemoteDisconnected(f"unexpected disconnect key={secret_key}")

    monkeypatch.setattr(cli_app, "daemon_status", _raise_http_exc)
    assert cli_app.main(["daemon", "status", "--config", str(toml2), "--json"]) == 1
    direct_err = json.loads(capsys.readouterr().err)["error"]
    assert "unexpected disconnect" in direct_err
    assert secret_key not in direct_err


def test_cli_wait_handles_lock_release_and_entrypoint_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yaw.cli import cli_entrypoint
    from yaw.cli.proc import (
        close_process_wait_handle,
        open_kqueue_wait_handle,
        open_process_wait_handle,
        probe_pid_exited,
        wait_lock_release,
        wait_process_handle,
    )
    from yaw.core import YawRuntimeError

    assert open_process_wait_handle(None) is None
    assert open_process_wait_handle(0) is None
    assert open_process_wait_handle(-1) is None
    close_process_wait_handle(None)
    close_process_wait_handle(("exited", 0))
    assert wait_process_handle(None, timeout=0.01) is False
    assert wait_process_handle(("exited", 0), timeout=0.01) is True

    if os.name == "nt":
        assert open_kqueue_wait_handle(os.getpid()) is None

    assert wait_process_handle(("pid", os.getpid()), timeout=0.05) is False
    assert probe_pid_exited(os.getpid()) is False

    self_handle = open_process_wait_handle(os.getpid())
    assert self_handle is not None
    close_process_wait_handle(self_handle)

    with subprocess.Popen([sys.executable, "-c", "pass"]) as dead_proc:
        dead_pid = int(dead_proc.pid)
        dead_proc.wait(timeout=10)
    assert wait_process_handle(("pid", dead_pid), timeout=0.05) is True
    assert probe_pid_exited(dead_pid) is True
    close_process_wait_handle(open_process_wait_handle(dead_pid))
    assert probe_pid_exited(999_999_999) is True
    assert open_process_wait_handle(999_999_999) == ("exited", 0)

    lock_path = tmp_path / "held.lock"
    held = filelock.FileLock(str(lock_path), timeout=0)
    held.acquire()
    try:
        with pytest.raises(YawRuntimeError, match="Timed out waiting") as exc_lock:
            wait_lock_release(lock_path, timeout=0.02)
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
    wait_lock_release(lock_path, timeout=2.0)
    t.join(timeout=2.0)

    # Verify in-process cli_entrypoint SIGINT handling (sets interrupted_signals + raises SystemExit(128+SIGINT))
    monkeypatch.setattr(sys, "argv", ["yaw", "config", "show"])
    monkeypatch.setattr("yaw.cli.app.main", lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(SystemExit) as exc_sig:
        cli_entrypoint()
    assert exc_sig.value.code == 128 + signal.SIGINT


def test_cli_daemon_stop_failure_paths_over_real_http_and_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.cli.daemon as cli_daemon
    from yaw.cli.daemon import daemon_stop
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
            daemon_stop(cfg)
        assert exc_no_tok.value.code == "NOT_READY"

        # 2. Empty control.token -> CONSISTENCY_ERROR
        write_text_atomic(tok_path, "   ")
        with pytest.raises(YawRuntimeError, match="control token is empty") as exc_empty_tok:
            daemon_stop(cfg)
        assert exc_empty_tok.value.code == "CONSISTENCY_ERROR"

        # 3. Valid token but nothing listening -> /status OSError -> NOT_READY
        write_text_atomic(tok_path, "valid-token-abc")
        with pytest.raises(YawRuntimeError, match="Failed to query daemon status") as exc_conn:
            daemon_stop(cfg)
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
        live_proc = subprocess.Popen([sys.executable, "-S", "-c", "import time; time.sleep(30)"])
        orig_send_stop = cli_daemon.send_stop_and_wait

        def _fast_send_stop(*args: Any, **kwargs: Any) -> tuple[int, bool]:
            kwargs["wait_timeout"] = 0.15
            return orig_send_stop(*args, **kwargs)

        monkeypatch.setattr(cli_daemon, "send_stop_and_wait", _fast_send_stop)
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
                    daemon_stop(live_cfg)
                assert exc_st_500.value.code == "NOT_READY"

                mode["status_code"] = 200
                mode["pid"] = int(live_proc.pid)

                mode["stop_mode"] = "403"
                with pytest.raises(YawRuntimeError, match="rejected control token") as exc_403:
                    daemon_stop(live_cfg)
                assert exc_403.value.code == "CONSISTENCY_ERROR"

                mode["stop_mode"] = "500"
                with pytest.raises(YawRuntimeError, match="returned HTTP 500") as exc_500:
                    daemon_stop(live_cfg)
                assert exc_500.value.code == "BUSY"

                mode["stop_mode"] = "drop"
                with pytest.raises(YawRuntimeError, match="Failed to send HTTP stop") as exc_drop:
                    daemon_stop(live_cfg)
                assert exc_drop.value.code == "BUSY"

                mode["stop_mode"] = "200"
                with pytest.raises(YawRuntimeError, match="Timed out waiting for daemon process exit") as exc_timeout:
                    daemon_stop(live_cfg)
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


def _assert_live_zero_timeout_sentinel(
    tmp_path: Path,
    err_log: Path,
    await_listening_sentinel: Any,
) -> None:
    ready_flag = tmp_path / "live_zero.ready"
    proc_live_zero = subprocess.Popen(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys, time; sys.stdout.write('YAW_LISTENING\\n'); sys.stdout.flush(); "
            "open(sys.argv[1], 'w').close(); time.sleep(5)",
            str(ready_flag),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        wait_until = time.monotonic() + 5.0
        while not ready_flag.exists() and time.monotonic() < wait_until:
            time.sleep(0.01)
        assert ready_flag.exists()
        assert proc_live_zero.poll() is None
        await_listening_sentinel(proc_live_zero, err_log, timeout=0.0)
        assert proc_live_zero.poll() is None
        assert proc_live_zero.stdout is not None and proc_live_zero.stdout.closed
    finally:
        if proc_live_zero.poll() is None:
            proc_live_zero.kill()
            proc_live_zero.wait(timeout=5)


def test_cli_await_sentinel_rollback_and_readiness_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaw.cli.daemon as cli_daemon
    from yaw.cli.daemon import (
        await_daemon_ready,
        rollback_started_daemon,
        startup_failure_detail,
    )
    from yaw.cli.proc import await_listening_sentinel
    from yaw.core import YawRuntimeError

    # 1. await_listening_sentinel: early exit with [BUSY] vs generic stderr, zero-timeout buffered drain,
    #    fast return without 0.5s stall when stdout remains open, and wait timeout kill
    err_log = tmp_path / "daemon.stderr.log"
    err_log.write_text("[BUSY] port already bound", encoding="utf-8")
    proc_busy = subprocess.Popen(
        [sys.executable, "-S", "-c", "import sys; sys.exit(1)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    with pytest.raises(YawRuntimeError, match="port already bound") as exc_busy:
        await_listening_sentinel(proc_busy, err_log)
    assert exc_busy.value.code == "BUSY"

    err_log.write_text("boom generic startup error", encoding="utf-8")
    proc_fail = subprocess.Popen(
        [sys.executable, "-S", "-c", "import sys; sys.exit(2)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    with pytest.raises(YawRuntimeError, match="boom generic startup error") as exc_not_ready:
        await_listening_sentinel(proc_fail, err_log)
    assert exc_not_ready.value.code == "NOT_READY"

    proc_zero_tmo = subprocess.Popen(
        [sys.executable, "-S", "-c", "import sys; sys.stdout.write('YAW_LISTENING\\n'); sys.stdout.flush()"],
        stdout=subprocess.PIPE,
        text=True,
    )
    proc_zero_tmo.wait(timeout=5)
    await_listening_sentinel(proc_zero_tmo, err_log, timeout=0.0)
    assert proc_zero_tmo.stdout is not None and proc_zero_tmo.stdout.closed

    proc_open_pipe = subprocess.Popen(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys, time; sys.stdout.write('YAW_LISTENING\\n'); sys.stdout.flush(); time.sleep(5)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        t0 = time.monotonic()
        await_listening_sentinel(proc_open_pipe, err_log, timeout=5.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25
        assert proc_open_pipe.stdout is not None and proc_open_pipe.stdout.closed
    finally:
        if proc_open_pipe.poll() is None:
            proc_open_pipe.kill()
            proc_open_pipe.wait(timeout=5)

    # Live child (poll() is None) with buffered YAW_LISTENING must survive timeout <= 0.0 via brief reader poll
    _assert_live_zero_timeout_sentinel(tmp_path, err_log, await_listening_sentinel)

    err_log.write_text("stalled before listen", encoding="utf-8")
    proc_hang = subprocess.Popen(
        [sys.executable, "-S", "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        with pytest.raises(YawRuntimeError, match="stalled before listen") as exc_timeout:
            await_listening_sentinel(proc_hang, err_log, timeout=0.2)
        assert exc_timeout.value.code == "NOT_READY"
        assert proc_hang.poll() is not None
    finally:
        if proc_hang.poll() is None:
            proc_hang.kill()
            proc_hang.wait(timeout=5)

    # 2. rollback_started_daemon: exited proc early return, no-PID kill, and HTTP stop timeout kill
    cfg = load_config(_write_toml(tmp_path / "rb", port=free_port(), http_port=free_port(), api_key="rb-secret-77"))
    rollback_started_daemon(cfg, proc_busy)

    proc_nopid = subprocess.Popen([sys.executable, "-S", "-c", "import time; time.sleep(30)"], text=True)
    try:
        rollback_started_daemon(cfg, proc_nopid)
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

        # startup_failure_detail falls back to redacted stderr_log when /status fails
        edge_log = edge_cfg.state_dir / "edge.stderr.log"
        edge_log.write_text("Crash with key=edge-secret-99", encoding="utf-8")
        detail = startup_failure_detail(edge_cfg, edge_log)
        assert "edge-secret-99" not in detail and "[REDACTED]" in detail

        # await_daemon_ready raises NOT_READY when /readyz returns 200 but /status returns 500
        mode["readyz"] = 200
        mode["status"] = 500
        with pytest.raises(YawRuntimeError, match="did not return a status payload") as exc_st:
            await_daemon_ready(edge_cfg, edge_log)
        assert exc_st.value.code == "NOT_READY"

        # rollback_started_daemon with live proc whose PID ignores HTTP stop -> timeout -> kill
        orig_send_stop = cli_daemon.send_stop_and_wait

        def _fast_send_stop(*args: Any, **kwargs: Any) -> tuple[int, bool]:
            kwargs["wait_timeout"] = 0.15
            return orig_send_stop(*args, **kwargs)

        monkeypatch.setattr(cli_daemon, "send_stop_and_wait", _fast_send_stop)
        proc_ignore = subprocess.Popen([sys.executable, "-S", "-c", "import time; time.sleep(30)"], text=True)
        try:
            mode["status"] = 200
            mode["pid"] = int(proc_ignore.pid)
            rollback_started_daemon(edge_cfg, proc_ignore)
            assert proc_ignore.poll() is not None
        finally:
            if proc_ignore.poll() is None:
                proc_ignore.kill()
                proc_ignore.wait(timeout=5)
    finally:
        edge_srv.shutdown()
        edge_srv.server_close()


def test_cli_non_loopback_headers_auth_and_stop_lock_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaw.cli.daemon as cli_daemon
    from yaw.cli.daemon import send_stop_and_wait
    from yaw.cli.http_client import connect_host_and_header, http_json
    from yaw.core import YawRuntimeError

    cfg_port_in_host = YawConfig(
        workspace_root=tmp_path,
        http_host="10.0.0.5",
        http_port=13306,
        allowed_hosts=("yaw.internal:14444",),
    )
    assert connect_host_and_header(cfg_port_in_host) == ("10.0.0.5", "yaw.internal:14444")

    cfg_bare_host = YawConfig(
        workspace_root=tmp_path,
        http_host="10.0.0.5",
        http_port=13306,
        allowed_hosts=("yaw.internal",),
    )
    assert connect_host_and_header(cfg_bare_host) == ("10.0.0.5", "yaw.internal:13306")

    cfg_wildcard = YawConfig(
        workspace_root=tmp_path,
        http_host="0.0.0.0",
        http_port=13306,
        allowed_hosts=("yaw.internal:14444",),
    )
    assert connect_host_and_header(cfg_wildcard) == ("127.0.0.1", "127.0.0.1:13306")

    seen: list[tuple[str, str, str | None]] = []

    class _HeaderHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            seen.append((self.path, self.headers.get("Host", ""), self.headers.get("Authorization")))
            body = b'{"lifecycle":"ready"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            body = b'{"status":"stopping"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _HeaderHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("YAW_AUTH_TOKEN", "env-bearer-tok")
        http_cfg = YawConfig(
            workspace_root=tmp_path,
            http_host="127.0.0.1",
            http_port=srv.server_port,
            auth_token="",
        )
        assert http_json(http_cfg, "GET", "/status", timeout=2.0)[0] == 200
        assert (
            http_json(http_cfg, "GET", "/status", timeout=2.0, headers={"Authorization": "Bearer custom-tok"})[0] == 200
        )
        assert http_json(http_cfg, "GET", "/healthz", timeout=2.0)[0] == 200
        assert seen == [
            ("/status", f"127.0.0.1:{srv.server_port}", "Bearer env-bearer-tok"),
            ("/status", f"127.0.0.1:{srv.server_port}", "Bearer custom-tok"),
            ("/healthz", f"127.0.0.1:{srv.server_port}", None),
        ]

        lock_path = tmp_path / "stop_fallback.lock"

        def _hold_and_release() -> None:
            worker_lock = filelock.FileLock(str(lock_path), timeout=0)
            worker_lock.acquire()
            try:
                acquired.set()
                time.sleep(0.08)
            finally:
                worker_lock.release()

        acquired = threading.Event()
        t_rel = threading.Thread(target=_hold_and_release, daemon=True)
        t_rel.start()
        assert acquired.wait(timeout=2.0)
        assert send_stop_and_wait(http_cfg, None, lock_path, "ctrl", wait_timeout=2.0) == (200, True)
        t_rel.join(timeout=2.0)

        lock = filelock.FileLock(str(lock_path), timeout=0)
        lock.acquire()
        try:
            with pytest.raises(YawRuntimeError, match="Timed out waiting") as exc_busy:
                send_stop_and_wait(http_cfg, None, lock_path, "ctrl", wait_timeout=0.05)
            assert exc_busy.value.code == "BUSY"
        finally:
            lock.release()

        # Simulate pid fallback handle explicitly
        monkeypatch.setattr(cli_daemon, "open_process_wait_handle", lambda _pid: ("pid", os.getpid()))
        acquired2 = threading.Event()

        def _hold_and_release2() -> None:
            worker_lock = filelock.FileLock(str(lock_path), timeout=0)
            worker_lock.acquire()
            try:
                acquired2.set()
                time.sleep(0.08)
            finally:
                worker_lock.release()

        t_rel2 = threading.Thread(target=_hold_and_release2, daemon=True)
        t_rel2.start()
        assert acquired2.wait(timeout=2.0)
        assert send_stop_and_wait(http_cfg, os.getpid(), lock_path, "ctrl", wait_timeout=2.0) == (200, True)
        t_rel2.join(timeout=2.0)
    finally:
        srv.shutdown()
        srv.server_close()
