"""Unified YAW CLI for daemon lifecycle, recall, QA, wiki linting, optimization, and config."""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import http.client
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path
from types import FrameType
from typing import Any, cast, override

from yaw.core import (
    DaemonStatus,
    ErrorCode,
    YawConfig,
    YawRuntimeError,
    get_config_value,
    is_strict_int,
    load_config,
    normalize_lf,
    redact_secrets,
    require_path,
    require_strict_int,
    set_config_value,
    strip_host_brackets,
    write_text_atomic,
)

_kernel32_box: list[Any] = []
_console_handlers: list[Any] = []


def _get_kernel32() -> Any:
    if os.name != "nt":
        return None
    if not _kernel32_box:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.WaitForSingleObject.restype = ctypes.c_uint32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        _kernel32_box.append(k32)
    return _kernel32_box[0]


def _acquire_probe_lock(lock_path: Path, *, timeout: float) -> Any:
    import filelock

    probe = filelock.FileLock(str(lock_path), timeout=timeout)
    try:
        probe.acquire(timeout=timeout)
    except filelock.Timeout:
        return None
    return probe


def _is_lock_held(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    if (probe := _acquire_probe_lock(lock_path, timeout=0)) is None:
        return True
    probe.release()
    return False


def _connect_host_and_header(cfg: YawConfig) -> tuple[str, str]:
    raw_host = strip_host_brackets(cfg.http_host.strip())
    connect_host = "127.0.0.1" if raw_host == "0.0.0.0" else ("::1" if raw_host == "::" else raw_host)
    host_hdr = f"[{connect_host}]:{cfg.http_port}" if ":" in connect_host else f"{connect_host}:{cfg.http_port}"
    return connect_host, host_hdr


def _http_json(
    cfg: YawConfig,
    method: str,
    path: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    host, host_hdr = _connect_host_and_header(cfg)
    req_headers = {"Host": host_hdr, "Connection": "close", **(headers or {})}
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    if raw_body is not None:
        req_headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection(host, cfg.http_port, timeout=timeout)
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        data = json.loads(raw) if raw.strip() else {}
        return int(resp.status), data if isinstance(data, dict) else {}
    finally:
        conn.close()


def _open_kqueue_wait_handle(pid: int) -> tuple[str, Any] | None:
    import select

    kq_fn, kev_fn = getattr(select, "kqueue", None), getattr(select, "kevent", None)
    kf, kn = getattr(select, "KQ_FILTER_PROC", None), getattr(select, "KQ_NOTE_EXIT", None)
    if kq_fn is None or kev_fn is None or kf is None or kn is None:
        return None
    kq = kq_fn()
    try:
        flags = int(getattr(select, "KQ_ADD", 0)) | int(getattr(select, "KQ_ONESHOT", 0))
        kq.control([kev_fn(int(pid), filter=kf, flags=flags, fflags=kn)], 0, 0)
        return ("kqueue", kq)
    except ProcessLookupError:
        kq.close()
        return ("exited", 0)
    except OSError:
        kq.close()
        return None


def _open_process_wait_handle(pid: int | None) -> tuple[str, Any] | None:
    if pid is None or pid <= 0:
        return None
    ipid = int(pid)
    if (k32 := _get_kernel32()) is not None:
        import ctypes

        handle = k32.OpenProcess(0x00100000, 0, ipid)
        if not handle:
            return ("exited", 0) if ctypes.get_last_error() == 87 else None
        return ("win32", int(handle))
    if (pidfd_open := getattr(os, "pidfd_open", None)) is not None:
        try:
            return ("pidfd", int(pidfd_open(ipid, 0)))
        except ProcessLookupError:
            return ("exited", 0)
        except OSError:
            pass
    return _open_kqueue_wait_handle(ipid) or ("pid", ipid)


def _close_process_wait_handle(handle_info: tuple[str, Any] | None) -> None:
    if handle_info is None:
        return
    kind, val = handle_info
    with contextlib.suppress(OSError):
        if kind == "win32" and (k32 := _get_kernel32()) is not None:
            k32.CloseHandle(val)
        elif kind == "pidfd":
            os.close(val)
        elif kind == "kqueue":
            val.close()


def _probe_pid_exited(pid: int) -> bool:
    if os.name == "nt":
        info = _open_process_wait_handle(pid)
        return False if info is None else _wait_process_handle(info, timeout=0.0)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _wait_process_handle(handle_info: tuple[str, Any] | None, *, timeout: float) -> bool:
    if handle_info is None or handle_info[0] == "exited":
        return True
    kind, val = handle_info
    if kind == "pid":
        return _probe_pid_exited(int(val))
    tmo = max(0.0, timeout)
    try:
        if kind == "win32" and (k32 := _get_kernel32()) is not None:
            return int(k32.WaitForSingleObject(val, int(tmo * 1000))) == 0
        if kind == "pidfd":
            import selectors

            with selectors.DefaultSelector() as selector:
                selector.register(val, selectors.EVENT_READ)
                return bool(selector.select(timeout=tmo))
        if kind == "kqueue":
            return bool(val.control(None, 1, tmo))
        return False
    finally:
        _close_process_wait_handle(handle_info)


def _wait_lock_release(lock_path: Path, *, timeout: float) -> None:
    if not _is_lock_held(lock_path):
        return
    if (probe := _acquire_probe_lock(lock_path, timeout=timeout)) is None:
        raise YawRuntimeError("BUSY", "Timed out waiting for daemon lock release.")
    probe.release()


def _read_text_if_file(path: Path, *, encoding: str = "utf-8", errors: str = "strict") -> str:
    return path.read_text(encoding=encoding, errors=errors).strip() if path.is_file() else ""


def _redact_status_payload(data: dict[str, Any], api_key: str, auth_token: str = "") -> dict[str, Any]:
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


def _daemon_status(cfg: YawConfig) -> dict[str, Any]:
    from yaw.runtime import control_token_path, read_db_chunk_count

    if _is_lock_held(require_path(cfg.lock_path, "lock_path")):
        try:
            code, data = _http_json(cfg, "GET", "/status", timeout=2.0)
            if code == 200 and data:
                return _redact_status_payload(data, cfg.api_key, cfg.auth_token)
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
    return _redact_status_payload(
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


def _spawn_daemon_process(cfg: YawConfig, config_path: Path | None) -> tuple[subprocess.Popen[str], Path]:
    state_dir = require_path(cfg.state_dir, "state_dir")
    cmd = [sys.executable, "-m", "yaw", "daemon", "run"]
    if config_path is not None:
        cmd.extend(["--config", str(config_path.resolve())])
    env = os.environ.copy()
    env["YAW_DAEMON_NOTIFY_STDOUT"] = "1"
    state_dir.mkdir(parents=True, exist_ok=True)
    stderr_log = state_dir / "daemon.stderr.log"
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    else:
        popen_kwargs["start_new_session"] = True
    with stderr_log.open("wb") as stderr_fh:
        proc = subprocess.Popen(cmd, stderr=stderr_fh, **popen_kwargs)
    return proc, stderr_log


def _await_listening_sentinel(proc: subprocess.Popen[str], stderr_log: Path) -> None:
    saw_listening = False
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                if raw_line.strip() == "YAW_LISTENING":
                    saw_listening = True
                    break
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    if saw_listening:
        return
    try:
        rc = proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait(timeout=2.0)
    err_tail = _read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
    code: ErrorCode = "BUSY" if "[BUSY]" in err_tail else "NOT_READY"
    raise YawRuntimeError(code, f"Daemon exited before listening (code={rc}): {err_tail or 'no stderr'}")


def _send_stop_and_wait(
    cfg: YawConfig,
    pid: int | None,
    lock_path: Path,
    token: str,
    *,
    http_timeout: float = 5.0,
    wait_timeout: float = 10.0,
) -> tuple[int, bool]:
    wait_handle = _open_process_wait_handle(pid)
    waited = False
    try:
        stop_code, _ = _http_json(
            cfg, "POST", "/_internal/stop", timeout=http_timeout, headers={"X-Yaw-Control-Token": token}
        )
        if stop_code != 200:
            return stop_code, False
        waited = True
        if wait_handle is not None and wait_handle[0] == "pid":
            _wait_lock_release(lock_path, timeout=wait_timeout)
            return stop_code, True
        return stop_code, _wait_process_handle(wait_handle, timeout=wait_timeout)
    finally:
        if not waited:
            _close_process_wait_handle(wait_handle)


def _wait_proc_quiet(proc: subprocess.Popen[str], timeout: float) -> None:
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=timeout)


def _rollback_started_daemon(cfg: YawConfig, proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    pid: int | None = None
    with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError):
        code, st = _http_json(cfg, "GET", "/status", timeout=2.0)
        raw_pid = st.get("pid")
        if code == 200 and is_strict_int(raw_pid, min_value=1):
            pid = int(raw_pid)
    if pid is not None:
        from yaw.runtime import control_token_path

        if token := _read_text_if_file(control_token_path(cfg), encoding="ascii"):
            lock_path = require_path(cfg.lock_path, "lock_path")
            with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError, YawRuntimeError):
                stop_code, exited = _send_stop_and_wait(cfg, pid, lock_path, token, http_timeout=5.0, wait_timeout=5.0)
                if stop_code == 200 and not exited and proc.poll() is None:
                    _wait_proc_quiet(proc, 5.0)
                if stop_code == 200 and (exited or proc.poll() is not None):
                    return
    if proc.poll() is None and pid is None:
        _wait_proc_quiet(proc, 2.0)
    if proc.poll() is None:
        proc.kill()
        _wait_proc_quiet(proc, 2.0)


def _startup_failure_detail(cfg: YawConfig, stderr_log: Path, exc: BaseException | None = None) -> str:
    if exc is None:
        with contextlib.suppress(OSError, http.client.HTTPException, json.JSONDecodeError):
            st_code, st = _http_json(cfg, "GET", "/status", timeout=2.0)
            if st_code == 200 and st.get("last_error"):
                return redact_secrets(str(st["last_error"]), cfg.api_key, cfg.auth_token)
    err_tail = _read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
    if exc is None:
        return redact_secrets(err_tail or "Daemon readiness failed.", cfg.api_key, cfg.auth_token)
    probe_err = f"{type(exc).__name__}: {exc}"
    return redact_secrets(
        f"{err_tail} ({probe_err})" if err_tail else f"Daemon readiness probe failed ({probe_err})",
        cfg.api_key,
        cfg.auth_token,
    )


def _await_daemon_ready(cfg: YawConfig, stderr_log: Path) -> dict[str, Any]:
    code, ready_body = _http_json(cfg, "GET", "/readyz?wait=30", timeout=35.0)
    if code != 200:
        raise YawRuntimeError("NOT_READY", _startup_failure_detail(cfg, stderr_log) or str(ready_body))
    st_code, st_body = _http_json(cfg, "GET", "/status", timeout=5.0)
    if st_code != 200 or not st_body:
        raise YawRuntimeError("NOT_READY", "Daemon status endpoint did not return a status payload.")
    return _redact_status_payload(st_body, cfg.api_key, cfg.auth_token)


def _daemon_start(cfg: YawConfig, config_path: Path | None) -> dict[str, Any]:
    if _is_lock_held(require_path(cfg.lock_path, "lock_path")):
        raise YawRuntimeError("BUSY", "Daemon is already running.")
    proc, stderr_log = _spawn_daemon_process(cfg, config_path)
    _await_listening_sentinel(proc, stderr_log)
    try:
        return _await_daemon_ready(cfg, stderr_log)
    except BaseException as exc:
        _rollback_started_daemon(cfg, proc)
        if isinstance(exc, (OSError, http.client.HTTPException, json.JSONDecodeError)):
            raise YawRuntimeError("NOT_READY", _startup_failure_detail(cfg, stderr_log, exc)) from exc
        raise


def _require_daemon_token(cfg: YawConfig) -> tuple[Path, str]:
    from yaw.runtime import control_token_path

    lock_path = require_path(cfg.lock_path, "lock_path")
    if not _is_lock_held(lock_path):
        raise YawRuntimeError("NOT_READY", "Daemon is not running.")
    tok_path = control_token_path(cfg)
    if not tok_path.is_file():
        raise YawRuntimeError("NOT_READY", "Daemon control token not found.")
    if not (token := tok_path.read_text(encoding="ascii").strip()):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Daemon control token is empty.")
    return lock_path, token


def _daemon_post_json(cfg: YawConfig, path: str, body: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    from typing import get_args

    _, token = _require_daemon_token(cfg)
    try:
        status, data = _http_json(cfg, "POST", path, timeout=timeout, headers={"X-Yaw-Control-Token": token}, body=body)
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


def _daemon_stop(cfg: YawConfig) -> dict[str, Any]:
    lock_path, token = _require_daemon_token(cfg)
    try:
        st_code, st_body = _http_json(cfg, "GET", "/status", timeout=5.0)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise YawRuntimeError("NOT_READY", f"Failed to query daemon status before stop: {exc}") from exc
    if st_code != 200:
        raise YawRuntimeError("NOT_READY", f"Daemon /status returned HTTP {st_code}.")
    raw_pid = st_body.get("pid")
    pid = int(raw_pid) if is_strict_int(raw_pid, min_value=1) else None
    try:
        stop_code, exited = _send_stop_and_wait(cfg, pid, lock_path, token, http_timeout=5.0, wait_timeout=10.0)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise YawRuntimeError("BUSY", f"Failed to send HTTP stop request: {exc}") from exc
    if stop_code == 403:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Daemon rejected control token.")
    if stop_code != 200:
        raise YawRuntimeError("BUSY", f"Daemon /_internal/stop returned HTTP {stop_code}.")
    if not exited:
        raise YawRuntimeError("BUSY", "Timed out waiting for daemon process exit.")
    _wait_lock_release(lock_path, timeout=2.0)
    return {"lifecycle": "stopped"}


def _require_non_empty_str(val: str, name: str) -> str:
    if not isinstance(val, str) or not (clean := val.strip()):
        raise YawRuntimeError("INVALID_INPUT", f"{name} must be a non-empty string.")
    return clean


_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_LLAMACPP_URL = "http://127.0.0.1:8888"
_HOOK_COMMAND = "yaw hooks run"
_EMBED_MODEL_HINTS = ("embed", "bge", "minilm", "nomic", "e5")
_HOOK_TARGET_DEFAULTS: dict[str, str] = {
    "claude-code": ".claude/settings.json",
    "cursor": ".cursor/hooks.json",
    "codex": ".codex/hooks.json",
    "opencode": ".opencode/hooks.json",
    "generic": ".yaw/hooks.json",
}


def _format_lint_text(report: dict[str, Any]) -> str:
    status = "ok" if report.get("ok") else "failed"
    cards_checked = int(report.get("cards_checked", 0))
    issues = report.get("issues") or ()
    if not issues:
        return f"{status}: checked {cards_checked} wiki card(s), 0 issues."
    stale_cards = report.get("stale_cards") or ()
    return "\n".join(
        [
            f"{status}: checked {cards_checked} wiki card(s), {len(stale_cards)} stale, {len(issues)} issue(s)",
            *[f"[{str(i['severity']).upper()}] {i['code']} {i['card_rel_path']}: {i['detail']}" for i in issues],
        ]
    )


def _format_heal_text(report: dict[str, Any]) -> str:
    checked = int(report.get("cards_checked", 0))
    stale = report.get("stale_cards") or ()
    queued = report.get("queued") or ()
    skipped = report.get("skipped") or ()
    lines = [f"heal: checked {checked} wiki card(s), {len(stale)} stale, {len(queued)} queued, {len(skipped)} skipped."]
    if queued:
        lines.append(f"queued: {', '.join(str(x) for x in queued)}")
    if skipped:
        lines.append(f"skipped: {', '.join(str(x) for x in skipped)}")
    return "\n".join(lines)


def _is_loopback_netloc(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _probe_http_json_url(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 2.0,
) -> tuple[int, dict[str, Any] | None, str]:
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback_netloc(url)
        else urllib.request.build_opener()
    )
    req_headers = {"Accept": "application/json", **(headers or {})}
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    if raw_body is not None:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=raw_body, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else None, ""
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        exc.close()
        return int(exc.code), None, err_text
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
        return 0, None, str(exc)


def _pick_models(names: Sequence[str]) -> tuple[str, str]:
    clean = [n.strip() for n in names if n.strip()]
    embed = next(
        (n for n in clean if any(hint in n.lower() for hint in _EMBED_MODEL_HINTS)),
        "embeddinggemma-2",
    )
    qa = next((n for n in clean if not any(hint in n.lower() for hint in _EMBED_MODEL_HINTS)), "gemma-4-e4b")
    return embed, qa


def _detect_inference_defaults(
    *,
    ollama_url: str | None = None,
    llamacpp_url: str | None = None,
) -> tuple[str, str, str, str]:
    ollama_root = (ollama_url or _DEFAULT_OLLAMA_URL).rstrip("/")
    st_ol, data_ol, _ = _probe_http_json_url(f"{ollama_root}/api/tags", timeout=1.0)
    if st_ol == 200 and isinstance(data_ol, dict):
        raw_models = data_ol.get("models")
        names = [
            str(m.get("name") or m.get("model") or "")
            for m in (raw_models if isinstance(raw_models, list) else ())
            if isinstance(m, dict)
        ]
        embed, qa = _pick_models(names)
        return "ollama", f"{ollama_root}/v1", embed, qa

    llama_root = (llamacpp_url or _DEFAULT_LLAMACPP_URL).rstrip("/")
    st_lc, data_lc, _ = _probe_http_json_url(f"{llama_root}/v1/models", timeout=1.0)
    if st_lc == 200 and isinstance(data_lc, dict):
        raw_data = data_lc.get("data")
        items = raw_data if isinstance(raw_data, list) else ()
        names = [str(m.get("id") or "") for m in items if isinstance(m, dict)]
        embed, qa = _pick_models(names)
        return "llamacpp", f"{llama_root}/v1", embed, qa

    if os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("YAW_API_KEY", "").strip():
        return "openai", "https://api.openai.com/v1", "text-embedding-3-small", "gpt-4o-mini"

    return "none", f"{llama_root}/v1", "embeddinggemma-2", "gemma-4-e4b"


def _render_init_toml(*, corpus_root: str, base_url: str, embedding_model: str, qa_model: str) -> str:
    return "\n".join(
        [
            "# YAW Vector Search & QA Daemon Configuration",
            "",
            "[paths]",
            f"corpus_root = {json.dumps(corpus_root)}",
            'wiki_root = ".yaw/wiki"',
            'raw_root = ".yaw/raw"',
            'db_path = ".yaw/yaw.db"',
            'lock_path = ".yaw/yaw.db.lock"',
            'state_dir = ".yaw/coco_lmdb"',
            'log_path = ".yaw/yaw.log"',
            'status_path = ".yaw/status.json"',
            'compiled_program_path = ".yaw/compiled_program.json"',
            'compiled_scout_path = ".yaw/compiled_scout.json"',
            "",
            "[ingestion]",
            "chunk_size = 1000",
            "chunk_overlap = 150",
            "min_chunk_size = 100",
            "embed_batch_size = 16",
            "",
            "[inference]",
            f"base_url = {json.dumps(base_url)}",
            '# api_key = ""',
            'provider = "openai"',
            f"embedding_model = {json.dumps(embedding_model)}",
            'embedding_task_mode = "distinct-titled"',
            "embed_max_in_flight = 4",
            f"qa_model = {json.dumps(qa_model)}",
            "react_max_iters = 6",
            "",
            "[runtime]",
            "queue_maxsize = 32",
            'http_host = "127.0.0.1"',
            "http_port = 13306",
            'http_path = "/mcp"',
            "",
            "[optimization]",
            'datasets = ["enterprise_rag_bench_dev"]',
            "max_queries = 162",
            "query_offset = 0",
            'auto = "light"',
            "",
        ]
    )


def _cmd_init(args: argparse.Namespace, config_path: Path | None) -> tuple[dict[str, Any], str]:
    toml_path = (config_path if config_path is not None else Path.cwd() / "yaw.toml").resolve()
    existed = toml_path.exists()
    if existed and not bool(args.force):
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Configuration file already exists: {toml_path} (pass --force to overwrite).",
        )
    ws = toml_path.parent
    corpus_val = _require_non_empty_str(str(args.corpus), "corpus")
    detected, det_url, det_embed, det_qa = _detect_inference_defaults()
    base_url = _require_non_empty_str(args.base_url, "base-url") if args.base_url is not None else det_url
    embedding_model = (
        _require_non_empty_str(args.embedding_model, "embedding-model")
        if args.embedding_model is not None
        else det_embed
    )
    qa_model = args.qa_model.strip() if isinstance(args.qa_model, str) else det_qa
    if args.base_url is not None:
        detected = "custom"

    candidate_cfg = YawConfig(
        workspace_root=ws,
        corpus_root=Path(corpus_val),
        wiki_root=Path(".yaw/wiki"),
        raw_root=Path(".yaw/raw"),
        base_url=base_url,
        embedding_model=embedding_model,
        qa_model=qa_model,
    )
    rendered = _render_init_toml(
        corpus_root=corpus_val,
        base_url=base_url,
        embedding_model=embedding_model,
        qa_model=qa_model,
    )
    assert (
        candidate_cfg.corpus_root is not None
        and candidate_cfg.raw_root is not None
        and candidate_cfg.wiki_root is not None
    )
    candidate_cfg.corpus_root.mkdir(parents=True, exist_ok=True)
    candidate_cfg.raw_root.mkdir(parents=True, exist_ok=True)
    candidate_cfg.wiki_root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(toml_path, rendered, newline="\n")
    cfg = load_config(toml_path)
    payload = {
        "config_path": str(toml_path),
        "workspace_root": str(cfg.workspace_root),
        "corpus_root": str(cfg.corpus_root),
        "wiki_root": str(cfg.wiki_root),
        "raw_root": str(cfg.raw_root),
        "detected": detected,
        "base_url": cfg.base_url,
        "embedding_model": cfg.embedding_model,
        "qa_model": cfg.qa_model,
        "overwritten": existed,
    }
    text = (
        f"Initialized {toml_path} (detected={detected}, base_url={cfg.base_url}, "
        f"embedding_model={cfg.embedding_model}, qa_model={cfg.qa_model or '<tier-0>'})."
    )
    return payload, text


def _extract_embedding_dim(data: dict[str, Any] | None) -> int | None:
    if not isinstance(data, dict) or not isinstance(items := data.get("data"), list) or not items:
        return None
    first = items[0]
    if not isinstance(first, dict):
        return None
    emb = first.get("embedding")
    if isinstance(emb, list):
        return len(emb) if emb else None
    if isinstance(emb, str) and emb:
        try:
            raw = base64.b64decode(emb, validate=True)
        except ValueError:
            return None
        return len(raw) // 4 if raw and len(raw) % 4 == 0 else None
    return None


def _doctor_check_inference(cfg: YawConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    base = cfg.base_url.rstrip("/")
    st_m, data_m, err_m = _probe_http_json_url(f"{base}/models", headers=headers, timeout=3.0)
    models = data_m.get("data") if isinstance(data_m, dict) else None
    inf_ok = st_m == 200
    if inf_ok and isinstance(models, list):
        inf_detail = f"Reachable ({len(models)} model(s))"
    else:
        inf_detail = f"HTTP {st_m}: {err_m}".strip()
    inf_check = {
        "name": "inference",
        "ok": inf_ok,
        "base_url": cfg.base_url,
        "status": st_m,
        "detail": redact_secrets(inf_detail, cfg.api_key, cfg.auth_token),
    }

    st_e, data_e, err_e = _probe_http_json_url(
        f"{base}/embeddings",
        method="POST",
        body={"model": cfg.embedding_model, "input": ["yaw doctor probe"]},
        headers=headers,
        timeout=5.0,
    )
    dim = _extract_embedding_dim(data_e) if st_e == 200 else None
    emb_ok = st_e == 200 and dim is not None and dim > 0
    emb_detail = f"embedding_model={cfg.embedding_model} dim={dim}" if emb_ok else f"HTTP {st_e}: {err_e}".strip()
    emb_check: dict[str, Any] = {
        "name": "embeddings",
        "ok": emb_ok,
        "model": cfg.embedding_model,
        "dim": dim,
        "detail": redact_secrets(emb_detail, cfg.api_key, cfg.auth_token),
    }
    return inf_check, emb_check


_PYPDF_EXTRACT_SCRIPT = (
    "import io, pypdf, sys; "
    "r = pypdf.PdfReader(io.BytesIO(sys.stdin.buffer.read())); "
    "pages = [str(p.extract_text() or '').strip() for p in r.pages]; "
    "sys.stdout.write('\\n\\n'.join(t for t in pages if t))"
)


def _doctor_check_sqlite(cfg: YawConfig, expected_dim: int | None) -> dict[str, Any]:
    from yaw.runtime import inspect_sqlite_health

    db_path = require_path(cfg.db_path, "db_path")
    try:
        info = inspect_sqlite_health(db_path)
    except (OSError, YawRuntimeError) as exc:
        detail = redact_secrets(str(exc), cfg.api_key, cfg.auth_token)
        return {
            "name": "sqlite",
            "ok": False,
            "initialized": db_path.is_file(),
            "db_path": str(db_path),
            "detail": detail,
        }
    if not info.get("initialized"):
        return {
            "name": "sqlite",
            "ok": bool(info.get("ok")),
            "initialized": False,
            "db_path": str(db_path),
            "detail": "SQLite FTS5 available; database not yet initialized.",
        }
    stored_dim = info.get("dim")
    dim_match = expected_dim is None or stored_dim is None or expected_dim == stored_dim
    ok = bool(info.get("ok")) and dim_match
    detail = f"journal_mode={info.get('journal_mode')}, chunks={info.get('chunk_count', 0)}"
    if missing := info.get("missing_tables"):
        detail += f", missing={list(missing)}"
    if not info.get("integrity_ok", True):
        detail += ", integrity_check=failed"
    if not dim_match:
        detail += f", dim_mismatch(live={expected_dim}, db={stored_dim})"
    return {
        "name": "sqlite",
        "ok": ok,
        "initialized": True,
        "journal_mode": info.get("journal_mode"),
        "num_chunks": info.get("chunk_count", 0),
        "stored_dim": stored_dim,
        "db_path": str(db_path),
        "detail": detail,
    }


def _doctor_check_daemon_and_mcp(cfg: YawConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        h_code, _ = _http_json(cfg, "GET", "/healthz", timeout=2.0)
        r_code, r_data = _http_json(cfg, "GET", "/readyz", timeout=2.0)
        daemon_ok = h_code == 200 and r_code == 200
        daemon_check = {
            "name": "daemon",
            "ok": daemon_ok,
            "healthz": h_code,
            "readyz": r_code,
            "status": r_data.get("status"),
            "detail": f"healthz={h_code}, readyz={r_code} ({r_data.get('status', 'unknown')})",
        }
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        daemon_check = {"name": "daemon", "ok": False, "detail": redact_secrets(str(exc), cfg.api_key, cfg.auth_token)}
        return daemon_check, {"name": "mcp", "ok": False, "detail": "Skipped: daemon unreachable."}

    host, host_hdr = _connect_host_and_header(cfg)
    auth_token = cfg.auth_token.strip() or os.environ.get("YAW_AUTH_TOKEN", "").strip()
    headers = {
        "Host": host_hdr,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Connection": "close",
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    init_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "yaw-doctor", "version": "1.0.0"},
            },
        }
    ).encode("utf-8")
    conn = http.client.HTTPConnection(host, cfg.http_port, timeout=3.0)
    try:
        conn.request("POST", cfg.http_path, body=init_body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        sid = resp.getheader("Mcp-Session-Id")
        ctype = (resp.getheader("Content-Type") or "").lower()
        msg = _parse_mcp_sse_or_json(raw, ctype)
        mcp_ok = 200 <= resp.status < 300 and isinstance(msg, dict) and "result" in msg and "error" not in msg
        server_info = msg.get("result", {}).get("serverInfo") if isinstance(msg, dict) else None
        mcp_check = {
            "name": "mcp",
            "ok": mcp_ok,
            "http_status": int(resp.status),
            "server_info": server_info,
            "detail": f"HTTP {resp.status}, initialize={'ok' if mcp_ok else 'failed'}",
        }
        if sid is not None and sid:
            with contextlib.suppress(OSError, http.client.HTTPException):
                del_hdrs = {"Host": host_hdr, "Mcp-Session-Id": sid, "Connection": "close"}
                if auth_token:
                    del_hdrs["Authorization"] = f"Bearer {auth_token}"
                conn2 = http.client.HTTPConnection(host, cfg.http_port, timeout=1.0)
                try:
                    conn2.request("DELETE", cfg.http_path, headers=del_hdrs)
                    conn2.getresponse().read()
                finally:
                    conn2.close()
        return daemon_check, mcp_check
    except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError) as exc:
        err_msg = redact_secrets(str(exc), cfg.api_key, cfg.auth_token)
        return daemon_check, {"name": "mcp", "ok": False, "detail": err_msg}
    finally:
        conn.close()


def _parse_mcp_sse_or_json(raw: str, content_type: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    if "text/event-stream" not in content_type:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    for line in text.splitlines():
        if line.startswith("data:"):
            block = line[5:].strip()
            if block and block != "[DONE]":
                with contextlib.suppress(json.JSONDecodeError):
                    parsed = json.loads(block)
                    if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                        return parsed
    return None


def _cmd_doctor(cfg: YawConfig, config_path: Path | None) -> tuple[dict[str, Any], str]:
    inf_check, emb_check = _doctor_check_inference(cfg)
    raw_dim = emb_check.get("dim")
    sqlite_check = _doctor_check_sqlite(cfg, raw_dim if isinstance(raw_dim, int) else None)
    daemon_check, mcp_check = _doctor_check_daemon_and_mcp(cfg)
    checks = [inf_check, emb_check, sqlite_check, daemon_check, mcp_check]
    ok = all(bool(c["ok"]) for c in checks)
    payload = {
        "ok": ok,
        "config_path": str(config_path.resolve()) if config_path is not None else str(cfg.workspace_root / "yaw.toml"),
        "checks": checks,
    }
    lines = [f"doctor: {'ok' if ok else 'failed'}"]
    for c in checks:
        mark = "OK" if c["ok"] else "FAIL"
        lines.append(f"[{mark}] {c['name']}: {c['detail']}")
    return payload, "\n".join(lines)


def _build_hook_manifest(target: str, mcp_url: str, *, existing_path: Path | None = None) -> dict[str, Any]:
    cmd = _HOOK_COMMAND
    if target == "claude-code":
        base: dict[str, Any] = {}
        if existing_path is not None and existing_path.is_file():
            loaded = json.loads(existing_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = loaded
        existing_hooks = base.get("hooks")
        hooks_map = dict(existing_hooks) if isinstance(existing_hooks, dict) else {}
        hooks_map.update(
            {
                "SessionStart": [{"matcher": "", "hooks": [{"type": "command", "command": cmd, "timeout": 10}]}],
                "UserPromptSubmit": [{"matcher": "", "hooks": [{"type": "command", "command": cmd, "timeout": 10}]}],
                "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": cmd, "timeout": 15}]}],
            }
        )
        base["hooks"] = hooks_map
        return base
    if target == "cursor":
        return {
            "version": 1,
            "hooks": {
                "sessionStart": [{"command": cmd}],
                "beforeSubmitPrompt": [{"command": cmd}],
                "stop": [{"command": cmd}],
            },
        }
    std_hooks = {
        "SessionStart": [{"type": "command", "command": cmd, "timeout": 10}],
        "PreInvocation": [{"type": "command", "command": cmd, "timeout": 10}],
        "Stop": [{"type": "command", "command": cmd, "timeout": 15}],
    }
    if target == "codex":
        return {"hooks": std_hooks, "mcpServers": {"yaw": {"url": mcp_url}}}
    if target == "opencode":
        return {"hooks": std_hooks, "mcp": {"yaw": {"type": "remote", "url": mcp_url}}}
    return {"yaw-librarian": {"enabled": True, **std_hooks}, "mcpServers": {"yaw": {"url": mcp_url}}}


def _cmd_hooks_install(args: argparse.Namespace, cfg: YawConfig) -> tuple[dict[str, Any], str]:
    target = str(args.target)
    default_rel = _HOOK_TARGET_DEFAULTS[target]
    out_path = Path(args.output).resolve() if args.output is not None else (cfg.workspace_root / default_rel).resolve()
    connect_host, _ = _connect_host_and_header(cfg)
    netloc = f"[{connect_host}]:{cfg.http_port}" if ":" in connect_host else f"{connect_host}:{cfg.http_port}"
    mcp_url = f"http://{netloc}{cfg.http_path}"
    manifest = _build_hook_manifest(target, mcp_url, existing_path=None if args.dry_run else out_path)
    rendered = json.dumps(manifest, indent=2) + "\n"
    if not bool(args.dry_run):
        write_text_atomic(out_path, rendered, newline="\n")
    payload = {
        "target": target,
        "output_path": str(out_path),
        "hook_command": _HOOK_COMMAND,
        "mcp_url": mcp_url,
        "dry_run": bool(args.dry_run),
        "written": not bool(args.dry_run),
        "manifest": manifest,
    }
    action = "Dry-run" if args.dry_run else "Installed"
    return payload, f"{action} {target} hook manifest at {out_path} -> {_HOOK_COMMAND}"


class _HtmlToMarkdownParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._chunks: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif self._skip_depth == 0:
            if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._chunks.append(f"\n\n{'#' * int(t[1])} ")
            elif t == "li":
                self._chunks.append("\n- ")
            elif t in ("p", "div", "section", "article", "blockquote", "pre", "tr"):
                self._chunks.append("\n\n")
            elif t == "br":
                self._chunks.append("\n")

    @override
    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in (
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "p",
            "div",
            "pre",
            "blockquote",
            "ul",
            "ol",
        ):
            self._chunks.append("\n\n")

    @override
    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self._chunks.append(data)

    def render(self) -> tuple[str, str]:
        raw = "".join(self._chunks)
        lines = [line.rstrip() for line in normalize_lf(raw).splitlines()]
        collapsed: list[str] = []
        blank_run = 0
        for line in lines:
            if not line.strip():
                blank_run += 1
                if blank_run <= 1 and collapsed:
                    collapsed.append("")
            else:
                blank_run = 0
                collapsed.append(line)
        title = " ".join("".join(self.title_parts).split()).strip()
        return title, "\n".join(collapsed).strip()


def _derive_ingest_slug(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw_name.strip().lower()).strip("-_")
    return (cleaned or "ingested")[:64]


def _load_ingest_bytes(source: str, cfg: YawConfig) -> tuple[bytes, str, str, str, str]:
    parsed = urllib.parse.urlsplit(source)
    if parsed.scheme in ("http", "https"):
        if not parsed.netloc:
            raise YawRuntimeError("INVALID_INPUT", f"Invalid URL: {source!r}")
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if _is_loopback_netloc(source)
            else urllib.request.build_opener()
        )
        req = urllib.request.Request(source, headers={"User-Agent": "yaw-ingest/1.0"})
        try:
            with opener.open(req, timeout=30.0) as resp:
                raw_bytes = bytes(resp.read())
                ctype = str(resp.headers.get_content_type() or "").lower()
        except (OSError, urllib.error.URLError) as exc:
            safe_url = redact_secrets(source, cfg.api_key, cfg.auth_token)
            raise YawRuntimeError("INVALID_INPUT", f"Failed to fetch URL {safe_url}: {exc}") from exc
        url_path = Path(parsed.path)
        stem = url_path.stem or (parsed.hostname or "ingested")
        safe_src = redact_secrets(source, cfg.api_key, cfg.auth_token)
        return raw_bytes, url_path.suffix.lower(), ctype, safe_src, stem
    if parsed.scheme and len(parsed.scheme) > 1:
        raise YawRuntimeError("INVALID_INPUT", f"Unsupported source URI scheme: {parsed.scheme!r}")
    src_path = Path(source).resolve()
    if not src_path.is_file():
        raise YawRuntimeError("INVALID_INPUT", f"Source file not found: {source}")
    try:
        rel_src = src_path.relative_to(cfg.workspace_root).as_posix()
    except ValueError:
        rel_src = src_path.name
    return src_path.read_bytes(), src_path.suffix.lower(), "", rel_src, src_path.stem


def _convert_ingest_bytes(raw_bytes: bytes, suffix: str, content_type: str) -> tuple[str, str]:
    if suffix == ".pdf" or content_type == "application/pdf":
        if importlib.util.find_spec("pypdf") is None:
            raise YawRuntimeError(
                "INVALID_INPUT",
                "PDF ingestion requires optional 'pypdf' package; install pypdf or ingest Markdown/HTML/text.",
            )
        proc = subprocess.run(
            [sys.executable, "-c", _PYPDF_EXTRACT_SCRIPT],
            input=raw_bytes,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise YawRuntimeError("INVALID_INPUT", f"Failed to extract PDF text: {err or 'unknown error'}")
        body = proc.stdout.decode("utf-8", errors="replace").strip()
        if not body:
            raise YawRuntimeError("INVALID_INPUT", "PDF contained no extractable text.")
        return "", body

    try:
        decoded = normalize_lf(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise YawRuntimeError("INVALID_INPUT", f"Source is not valid UTF-8 text: {exc}") from exc

    if suffix in (".html", ".htm") or content_type in ("text/html", "application/xhtml+xml"):
        parser = _HtmlToMarkdownParser()
        parser.feed(decoded)
        parser.close()
        title, body = parser.render()
        if not body:
            raise YawRuntimeError("INVALID_INPUT", "HTML source contained no extractable text.")
        return title, body

    lines = decoded.splitlines()
    extracted_title = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            extracted_title = stripped[2:].strip()
        break
    body = decoded.strip()
    if not body:
        raise YawRuntimeError("INVALID_INPUT", "Source file is empty.")
    return extracted_title, body


def _cmd_ingest(args: argparse.Namespace, cfg: YawConfig) -> tuple[dict[str, Any], str]:
    from yaw.wiki import validate_wiki_slug, write_raw_note

    source = _require_non_empty_str(str(args.source), "source")
    raw_bytes, suffix, ctype, safe_src, default_stem = _load_ingest_bytes(source, cfg)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    extracted_title, body_text = _convert_ingest_bytes(raw_bytes, suffix, ctype)
    raw_slug = str(args.slug).strip() if args.slug is not None else _derive_ingest_slug(default_stem)
    slug = validate_wiki_slug(raw_slug)
    title = (
        _require_non_empty_str(str(args.title), "title")
        if args.title is not None
        else (extracted_title or slug.replace("-", " ").replace("_", " ").title())
    )
    kind = _require_non_empty_str(str(args.kind), "kind")
    raw_root = cfg.raw_root if cfg.raw_root is not None else (cfg.workspace_root / ".yaw" / "raw").resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    provenance_body = f"> Source: {safe_src}\n> SHA-256: {sha256_hex}\n\n{body_text}"
    target_path, changed = write_raw_note(raw_root, slug, title, provenance_body, kind=kind)
    watched = cfg.raw_root is not None
    payload = {
        "path": str(target_path),
        "slug": slug,
        "title": title,
        "kind": kind,
        "source": safe_src,
        "sha256": sha256_hex,
        "changed": changed,
        "watched": watched,
    }
    msg = f"Ingested {safe_src} -> {target_path} (sha256={sha256_hex[:12]})"
    if not watched:
        msg += f"\nWarning: paths.raw_root is not configured; {raw_root} is not watched by yaw daemon."
    return payload, msg


def _redact_config_value(key: str | None, val: Any) -> Any:
    if isinstance(val, dict):
        return {k: ("[REDACTED]" if k in ("api_key", "auth_token") and v else v) for k, v in val.items()}
    if key is not None and key.strip().split(".")[-1] in ("api_key", "auth_token") and val:
        return "[REDACTED]"
    return val


class _LazyVersionAction(argparse.Action):
    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        from importlib.metadata import version as pkg_version

        _ = (namespace, values, option_string)
        sys.stdout.write(f"{parser.prog} {pkg_version('yaw')}\n")
        sys.stdout.flush()
        parser.exit()


def _build_parser() -> argparse.ArgumentParser:
    from yaw.runtime import MAX_RECALL_TOP_K

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, metavar="PATH", help="Path to yaw.toml")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    parser = argparse.ArgumentParser(
        prog="yaw", parents=[common], description="YAW local-first Librarian retrieval and QA CLI"
    )
    parser.add_argument(
        "-V", "--version", action=_LazyVersionAction, nargs=0, help="show program's version number and exit"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub_daemon = sub.add_parser("daemon", parents=[common], help="Manage the YAW HTTP daemon").add_subparsers(
        dest="daemon_cmd", required=True
    )
    for name in ("run", "start", "stop", "status"):
        sub_daemon.add_parser(name, parents=[common], help=f"{name.capitalize()} daemon")

    p_recall = sub.add_parser("recall", parents=[common], help="Run daemon-backed zero-LLM passage recall")
    p_recall.add_argument("query", help="Search query")
    p_recall.add_argument("--top-k", type=int, default=5, help=f"Maximum passages to return (1-{MAX_RECALL_TOP_K})")

    p_qa = sub.add_parser("qa", parents=[common], help="Run daemon-backed ReAct multi-hop question answering")
    p_qa.add_argument("question", help="Question to answer")

    p_lint = sub.add_parser("lint", parents=[common], help="Verify wiki cards against physical disk fingerprints")
    p_lint.add_argument("--heal", action="store_true", default=False, help="Queue stale wiki cards for daemon healing")
    p_lint.add_argument("--max-cards", type=int, default=10, help="Maximum stale cards to queue when --heal is set")

    p_init = sub.add_parser("init", parents=[common], help="Initialize yaw.toml and .yaw directories")
    p_init.add_argument("--force", action="store_true", default=False, help="Overwrite an existing yaw.toml")
    p_init.add_argument("--corpus", default="corpus", help="Corpus directory path (default: corpus)")
    p_init.add_argument("--base-url", default=None, help="Explicit inference OpenAI-compatible base URL")
    p_init.add_argument("--embedding-model", default=None, help="Override detected embedding model")
    p_init.add_argument("--qa-model", default=None, help="Override detected QA chat model (empty string for Tier-0)")

    sub.add_parser("doctor", parents=[common], help="Check inference, embeddings, SQLite, daemon, and MCP health")

    sub_hooks = sub.add_parser("hooks", parents=[common], help="Manage agent harness hook adapters").add_subparsers(
        dest="hooks_cmd", required=True
    )
    sub_hooks.add_parser("run", parents=[common], help="Run the SessionStart/PreInvocation/Stop stdin/stdout hook")
    p_hooks_install = sub_hooks.add_parser("install", parents=[common], help="Install thin harness hook manifest")
    p_hooks_install.add_argument(
        "--target",
        choices=("claude-code", "cursor", "codex", "opencode", "generic"),
        required=True,
        help="Target agent harness",
    )
    p_hooks_install.add_argument("--output", default=None, help="Override output manifest file path")
    p_hooks_install.add_argument("--dry-run", action="store_true", default=False, help="Print without writing files")

    p_ingest = sub.add_parser("ingest", parents=[common], help="Ingest a file or URL into .yaw/raw Markdown")
    p_ingest.add_argument("source", help="Local file path or http(s) URL")
    p_ingest.add_argument("--slug", default=None, help="Target slug under raw_root (without .md)")
    p_ingest.add_argument("--title", default=None, help="Override note H1 title")
    p_ingest.add_argument("--kind", default="ingest", help="Raw note kind metadata (default: ingest)")

    p_dspy = (
        sub.add_parser("optimize", parents=[common], help="Optimize QA prompts with GEPA")
        .add_subparsers(dest="optimize_cmd", required=True)
        .add_parser("dspy", parents=[common], help="Compile bare ReAct QA instructions with GEPA")
    )
    p_dspy.add_argument("--dataset", nargs="+", default=None, dest="datasets")
    for flag in ("--max-queries", "--query-offset", "--max-metric-calls", "--threads"):
        p_dspy.add_argument(flag, type=int, default=None)
    p_dspy.add_argument("--auto", choices=("light", "medium", "heavy"), default=None)
    p_dspy.add_argument("--stage", choices=("all", "scout", "qa"), default="all")
    p_dspy.add_argument("--fresh", action="store_true", default=False)

    sub_cfg = sub.add_parser("config", parents=[common], help="Inspect or update yaw.toml settings").add_subparsers(
        dest="config_cmd", required=True
    )
    sub_cfg.add_parser("show", parents=[common], help="Show resolved configuration")
    sub_cfg.add_parser("get", parents=[common], help="Read a configuration key").add_argument(
        "key", nargs="?", default=None
    )
    p_set = sub_cfg.add_parser("set", parents=[common], help="Set a configuration key")
    p_set.add_argument("key")
    p_set.add_argument("value")
    return parser


def _dispatch_daemon_command(args: argparse.Namespace, cfg: YawConfig, config_path: Path | None) -> tuple[Any, str]:
    if args.daemon_cmd == "run":
        from yaw.mcp_server import serve_http

        serve_http(cfg, notify_stdout=os.environ.get("YAW_DAEMON_NOTIFY_STDOUT") == "1")
        payload: dict[str, Any] = {"lifecycle": "stopped"}
    elif args.daemon_cmd == "start":
        payload = _daemon_start(cfg, config_path)
    elif args.daemon_cmd == "stop":
        payload = _daemon_stop(cfg)
    else:
        payload = _daemon_status(cfg)
    return payload, json.dumps(payload, indent=2)


def _dispatch_config_command(args: argparse.Namespace, config_path: Path | None) -> tuple[Any, str]:
    if args.config_cmd == "show" or (args.config_cmd == "get" and args.key is None):
        data = _redact_config_value(None, get_config_value(config_path))
        return data, "\n".join([f"{k} = {v}" for k, v in data.items()])
    if args.config_cmd == "get":
        val = _redact_config_value(args.key, get_config_value(config_path, args.key))
        return {"key": args.key, "value": val}, (val if isinstance(val, str) else json.dumps(val))
    resolved_key, parsed_val = set_config_value(args.key, args.value, config_path)
    display_val = _redact_config_value(resolved_key, parsed_val)
    return {"key": resolved_key, "value": display_val}, f"{resolved_key} = {display_val}"


def _dispatch_query_command(args: argparse.Namespace, cfg: YawConfig) -> tuple[Any, str]:
    from yaw.runtime import MAX_RECALL_TOP_K, format_recall_text

    if args.command == "recall":
        clean_q = _require_non_empty_str(args.query, "query")
        require_strict_int(args.top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
        payload = _daemon_post_json(cfg, "/_internal/recall", {"query": clean_q, "top_k": args.top_k}, timeout=60.0)
        return payload, format_recall_text(payload)
    payload = _daemon_post_json(
        cfg, "/_internal/qa", {"question": _require_non_empty_str(args.question, "question")}, timeout=300.0
    )
    cites = format_recall_text({"results": payload["citations"]}) if payload["citations"] else ""
    return payload, f"{payload['answer']}\n\n{cites}" if cites else payload["answer"]


def _dispatch_command(args: argparse.Namespace, config_path: Path | None, err_ctx: dict[str, str]) -> tuple[Any, str]:
    if args.command == "init":
        return _cmd_init(args, config_path)
    if args.command == "config":
        return _dispatch_config_command(args, config_path)
    cfg = load_config(config_path)
    err_ctx["api_key"] = cfg.api_key
    err_ctx["auth_token"] = cfg.auth_token
    if args.command == "doctor":
        return _cmd_doctor(cfg, config_path)
    if args.command == "hooks":
        return _cmd_hooks_install(args, cfg)
    if args.command == "ingest":
        return _cmd_ingest(args, cfg)
    if args.command == "daemon":
        return _dispatch_daemon_command(args, cfg, config_path)
    if args.command in ("recall", "qa"):
        return _dispatch_query_command(args, cfg)
    if args.command == "lint":
        if bool(args.heal):
            require_strict_int(args.max_cards, "lint(): max_cards", min_value=1)
            payload = _daemon_post_json(cfg, "/_internal/heal", {"max_cards": args.max_cards}, timeout=60.0)
            return payload, _format_heal_text(payload)
        from yaw.wiki import lint_wiki

        payload = lint_wiki(cfg).to_dict()
        return payload, _format_lint_text(payload)

    from yaw.optimize import optimize_dspy

    payload = optimize_dspy(
        cfg,
        datasets=",".join(args.datasets) if args.datasets else None,
        max_queries=args.max_queries,
        query_offset=args.query_offset,
        auto=args.auto,
        max_metric_calls=args.max_metric_calls,
        threads=args.threads,
        fresh=args.fresh,
        stage=args.stage,
    )
    return payload, json.dumps(payload, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, dispatch commands, and map errors to structured exit codes."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2

    if args.command == "hooks" and args.hooks_cmd == "run":
        from yaw.runtime.session_hook import main as run_session_hook

        raw_cfg = getattr(args, "config", None)
        return run_session_hook(config_path=Path(raw_cfg) if raw_cfg is not None else None)

    raw_cfg = getattr(args, "config", None)
    config_path = Path(raw_cfg) if raw_cfg is not None else None
    json_out = bool(getattr(args, "json", False))
    pending_secret = ""
    if (
        args.command == "config"
        and getattr(args, "config_cmd", None) == "set"
        and str(getattr(args, "key", "")).strip().split(".")[-1] in ("api_key", "auth_token")
    ):
        pending_secret = str(getattr(args, "value", ""))
    err_ctx: dict[str, str] = {"api_key": "", "auth_token": ""}

    try:
        with contextlib.redirect_stdout(sys.stderr) if json_out else contextlib.nullcontext():
            payload, text = _dispatch_command(args, config_path, err_ctx)
        print(json.dumps(payload, indent=2, allow_nan=False) if json_out else text)
        if args.command == "lint":
            if bool(getattr(args, "heal", False)):
                return 0 if (bool(payload.get("ok", False)) or bool(payload.get("queued"))) else 1
            return 1 if not bool(payload.get("ok", False)) else 0
        if args.command == "doctor":
            return 0 if bool(payload.get("ok", False)) else 1
        return 0
    except (YawRuntimeError, ValueError, KeyError, FileNotFoundError, OSError, http.client.HTTPException) as exc:
        err_key = err_ctx["api_key"]
        err_auth = err_ctx["auth_token"]
        if args.command == "config":
            with contextlib.suppress(YawRuntimeError, ValueError, FileNotFoundError, OSError):
                loaded_err_cfg = load_config(config_path)
                err_key, err_auth = loaded_err_cfg.api_key, loaded_err_cfg.auth_token
        msg = redact_secrets(str(exc), err_key, err_auth)
        if pending_secret:
            msg = redact_secrets(msg, pending_secret)
            if (escaped := repr(pending_secret)[1:-1]) != pending_secret:
                msg = redact_secrets(msg, escaped)
        sys.stderr.write((json.dumps({"error": msg}) if json_out else msg) + "\n")
        return 1


def _install_win32_console_handler(interrupted_signals: list[int], console_signals: list[int]) -> None:
    if (k32 := _get_kernel32()) is None:
        return
    import ctypes

    handler_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)

    def console_interrupt(event: int) -> bool:
        if event not in (0, 1):
            return False
        signum = signal.SIGINT if event == 0 else signal.SIGBREAK
        if console_signals or interrupted_signals:
            os._exit(128 + signum)
        console_signals.append(signum)
        os.write(2, b"Interrupt received; signal again to force exit.\n")
        return False

    handler = handler_type(console_interrupt)
    k32.SetConsoleCtrlHandler.argtypes = [handler_type, ctypes.c_int]
    k32.SetConsoleCtrlHandler.restype = ctypes.c_int
    if not k32.SetConsoleCtrlHandler(handler, 1):
        raise ctypes.WinError()
    _console_handlers.append(handler)


def _restore_signal_handlers(
    interrupted_signals: list[int], console_signals: list[int], previous: dict[signal.Signals, Any]
) -> None:
    if interrupted_signals or console_signals:
        return
    if _console_handlers and (k32 := _get_kernel32()) is not None:
        import ctypes

        while _console_handlers:
            if not k32.SetConsoleCtrlHandler(_console_handlers.pop(), 0):
                raise ctypes.WinError()
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def cli_entrypoint() -> None:
    """Run the CLI with graceful interruption and a repeated-signal escape hatch."""
    interrupted_signals: list[int] = []
    console_signals: list[int] = []

    def interrupt(signum: int, _frame: FrameType | None) -> None:
        if interrupted_signals:
            os._exit(128 + signum)
        interrupted_signals.append(signum)
        if not console_signals:
            os.write(2, b"Interrupt received; signal again to force exit.\n")
        raise KeyboardInterrupt

    signals = (signal.SIGINT, signal.SIGTERM)
    if (sigbreak := getattr(signal, "SIGBREAK", None)) is not None:
        signals += (sigbreak,)
    previous = {sig: signal.signal(sig, interrupt) for sig in signals}
    _install_win32_console_handler(interrupted_signals, console_signals)
    try:
        code = main()
    except KeyboardInterrupt:
        last_sig = interrupted_signals[-1] if interrupted_signals else signal.SIGINT
        code = 128 + last_sig
        sys.stderr.write("Interrupted.\n")
    finally:
        _restore_signal_handlers(interrupted_signals, console_signals, previous)
    raise SystemExit(code)
