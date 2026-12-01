"""Daemon lifecycle orchestration, status redaction, and internal HTTP RPCs."""

from __future__ import annotations

import contextlib
import http.client
import json
import subprocess
from pathlib import Path
from typing import Any, cast, get_args

from yaw.cli.http_client import http_json
from yaw.cli.proc import (
    await_listening_sentinel,
    close_process_wait_handle,
    is_lock_held,
    open_process_wait_handle,
    read_text_if_file,
    spawn_daemon_process,
    wait_lock_release,
    wait_process_handle,
)
from yaw.core import (
    DaemonStatus,
    ErrorCode,
    YawConfig,
    YawRuntimeError,
    is_strict_int,
    redact_secrets,
    require_path,
)


def redact_status_payload(data: dict[str, Any], api_key: str, auth_token: str = "") -> dict[str, Any]:
    """Normalize and secret-redact a daemon status dictionary."""
    raw_err, raw_sync, raw_pid = data.get("last_error"), data.get("last_sync_at"), data.get("pid")
    err = redact_secrets(str(raw_err), api_key, auth_token) if raw_err else None
    last_sync_at = float(raw_sync) if isinstance(raw_sync, (int, float)) and not isinstance(raw_sync, bool) else None
    pid = int(raw_pid) if is_strict_int(raw_pid, min_value=1) else None
    return DaemonStatus(
        lifecycle=str(data.get("lifecycle", "starting")),
        provider_ready=bool(data.get("provider_ready", False)),
        sync_state=str(data.get("sync_state", "syncing")),
        queue_depth=int(data.get("queue_depth", 0)),
        active_op=data.get("active_op"),
        last_error=err,
        last_sync_at=last_sync_at,
        pid=pid,
        num_chunks=int(data.get("num_chunks", 0)),
    ).to_dict()


def daemon_status(cfg: YawConfig) -> dict[str, Any]:
    """Inspect live or stopped daemon status from HTTP `/status` and `.yaw/status.json`."""
    from yaw.runtime import control_token_path, read_db_chunk_count

    if is_lock_held(require_path(cfg.lock_path, "lock_path")):
        try:
            code, data = http_json(cfg, "GET", "/status", timeout=2.0)
            if code == 200 and data:
                return redact_status_payload(data, cfg.api_key, cfg.auth_token)
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            pass
        if control_token_path(cfg).is_file():
            return DaemonStatus(
                lifecycle="starting",
                sync_state="syncing",
                num_chunks=read_db_chunk_count(require_path(cfg.db_path, "db_path")),
            ).to_dict()
    status_path = require_path(cfg.status_path, "status_path")
    status_data: dict[str, Any] = {}
    if status_path.is_file():
        status_data = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(status_data, dict):
            raise ValueError(f"Invalid status payload in {status_path}")
    return redact_status_payload(
        {
            "lifecycle": "stopped",
            "sync_state": "idle",
            "last_error": status_data.get("last_error"),
            "last_sync_at": status_data.get("last_sync_at"),
            "num_chunks": read_db_chunk_count(require_path(cfg.db_path, "db_path")),
        },
        cfg.api_key,
        cfg.auth_token,
    )


def send_stop_and_wait(
    cfg: YawConfig,
    pid: int | None,
    lock_path: Path,
    token: str,
    *,
    http_timeout: float = 5.0,
    wait_timeout: float = 10.0,
) -> tuple[int, bool]:
    """Send `/_internal/stop` and wait for process exit or lock release."""
    wait_handle = open_process_wait_handle(pid)
    waited = False
    try:
        stop_code, _ = http_json(
            cfg, "POST", "/_internal/stop", timeout=http_timeout, headers={"X-Yaw-Control-Token": token}
        )
        if stop_code != 200:
            return stop_code, False
        waited = True
        if wait_handle is None or wait_handle[0] == "pid":
            wait_lock_release(lock_path, timeout=wait_timeout)
            return stop_code, True
        return stop_code, wait_process_handle(wait_handle, timeout=wait_timeout)
    finally:
        if not waited:
            close_process_wait_handle(wait_handle)


def _wait_proc_quiet(proc: subprocess.Popen[str], timeout: float) -> None:
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=timeout)


def rollback_started_daemon(cfg: YawConfig, proc: subprocess.Popen[str]) -> None:
    """Stop or kill a newly started daemon when readiness probing fails."""
    if proc.poll() is not None:
        return
    pid: int | None = None
    with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError):
        code, st = http_json(cfg, "GET", "/status", timeout=2.0)
        raw_pid = st.get("pid")
        if code == 200 and is_strict_int(raw_pid, min_value=1):
            pid = int(raw_pid)
    if pid is not None:
        from yaw.runtime import control_token_path

        if token := read_text_if_file(control_token_path(cfg), encoding="ascii"):
            lock_path = require_path(cfg.lock_path, "lock_path")
            with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError, YawRuntimeError):
                stop_code, exited = send_stop_and_wait(cfg, pid, lock_path, token, http_timeout=5.0, wait_timeout=5.0)
                if stop_code == 200 and not exited and proc.poll() is None:
                    _wait_proc_quiet(proc, 5.0)
                if stop_code == 200 and (exited or proc.poll() is not None):
                    return
    if proc.poll() is None and pid is None:
        _wait_proc_quiet(proc, 2.0)
    if proc.poll() is None:
        proc.kill()
        _wait_proc_quiet(proc, 2.0)


def startup_failure_detail(cfg: YawConfig, stderr_log: Path, exc: BaseException | None = None) -> str:
    """Build a redacted diagnostic string when daemon startup fails."""
    if exc is None:
        with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError):
            st_code, st = http_json(cfg, "GET", "/status", timeout=2.0)
            if st_code == 200 and st.get("last_error"):
                return redact_secrets(str(st["last_error"]), cfg.api_key, cfg.auth_token)
    err_tail = read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
    if exc is None:
        return redact_secrets(err_tail or "Daemon readiness failed.", cfg.api_key, cfg.auth_token)
    probe_err = f"{type(exc).__name__}: {exc}"
    return redact_secrets(
        f"{err_tail} ({probe_err})" if err_tail else f"Daemon readiness probe failed ({probe_err})",
        cfg.api_key,
        cfg.auth_token,
    )


def await_daemon_ready(cfg: YawConfig, stderr_log: Path) -> dict[str, Any]:
    """Wait for `/readyz?wait=30` and return the redacted `/status` payload."""
    code, ready_body = http_json(cfg, "GET", "/readyz?wait=30", timeout=35.0)
    if code != 200:
        raise YawRuntimeError("NOT_READY", startup_failure_detail(cfg, stderr_log) or str(ready_body))
    st_code, st_body = http_json(cfg, "GET", "/status", timeout=5.0)
    if st_code != 200 or not st_body:
        raise YawRuntimeError("NOT_READY", "Daemon status endpoint did not return a status payload.")
    return redact_status_payload(st_body, cfg.api_key, cfg.auth_token)


def daemon_start(cfg: YawConfig, config_path: Path | None) -> dict[str, Any]:
    """Start the detached daemon and block until ready or roll back on error."""
    if is_lock_held(require_path(cfg.lock_path, "lock_path")):
        raise YawRuntimeError("BUSY", "Daemon is already running.")
    proc, stderr_log = spawn_daemon_process(cfg, config_path)
    await_listening_sentinel(proc, stderr_log)
    try:
        return await_daemon_ready(cfg, stderr_log)
    except BaseException as exc:
        rollback_started_daemon(cfg, proc)
        if isinstance(exc, (OSError, http.client.HTTPException, json.JSONDecodeError)):
            raise YawRuntimeError("NOT_READY", startup_failure_detail(cfg, stderr_log, exc)) from exc
        raise


def require_daemon_token(cfg: YawConfig) -> tuple[Path, str]:
    """Verify the daemon lock is held and return `(lock_path, control_token)`."""
    from yaw.runtime import control_token_path

    lock_path = require_path(cfg.lock_path, "lock_path")
    if not is_lock_held(lock_path):
        raise YawRuntimeError("NOT_READY", "Daemon is not running.")
    tok_path = control_token_path(cfg)
    if not tok_path.is_file():
        raise YawRuntimeError("NOT_READY", "Daemon control token not found.")
    if not (token := tok_path.read_text(encoding="ascii").strip()):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Daemon control token is empty.")
    return lock_path, token


def daemon_post_json(cfg: YawConfig, path: str, body: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """Send an authenticated POST request to `/_internal/*` on the running daemon."""
    _, token = require_daemon_token(cfg)
    try:
        status, data = http_json(cfg, "POST", path, timeout=timeout, headers={"X-Yaw-Control-Token": token}, body=body)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise YawRuntimeError("NOT_READY", f"Failed to query daemon at {path}: {exc}") from exc
    if status == 200:
        return data
    if status == 403 and "code" not in data:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Daemon rejected control token.")
    raw_code = data.get("code")
    if isinstance(raw_code, str) and raw_code in get_args(ErrorCode):
        code = cast(ErrorCode, raw_code)
    elif status == 503:
        code = "NOT_READY"
    elif status == 409:
        code = "BUSY"
    else:
        code = "INVALID_INPUT"
    raw_err = str(data.get("error") or f"Daemon {path} returned HTTP {status}.")
    raise YawRuntimeError(code, raw_err.removeprefix(f"[{code}] "))


def daemon_stop(cfg: YawConfig) -> dict[str, Any]:
    """Gracefully stop the running daemon and verify lock release."""
    lock_path, token = require_daemon_token(cfg)
    try:
        st_code, st_body = http_json(cfg, "GET", "/status", timeout=5.0)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise YawRuntimeError("NOT_READY", f"Failed to query daemon status before stop: {exc}") from exc
    if st_code != 200:
        raise YawRuntimeError("NOT_READY", f"Daemon /status returned HTTP {st_code}.")
    raw_pid = st_body.get("pid")
    pid = int(raw_pid) if is_strict_int(raw_pid, min_value=1) else None
    try:
        stop_code, exited = send_stop_and_wait(cfg, pid, lock_path, token, http_timeout=5.0, wait_timeout=10.0)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise YawRuntimeError("BUSY", f"Failed to send HTTP stop request: {exc}") from exc
    if stop_code == 403:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Daemon rejected control token.")
    if stop_code != 200:
        raise YawRuntimeError("BUSY", f"Daemon /_internal/stop returned HTTP {stop_code}.")
    if not exited:
        raise YawRuntimeError("BUSY", "Timed out waiting for daemon process exit.")
    wait_lock_release(lock_path, timeout=2.0)
    return {"lifecycle": "stopped"}
