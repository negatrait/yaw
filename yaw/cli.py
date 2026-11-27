"""Unified YAW CLI for daemon lifecycle, recall, QA, wiki linting, optimization, and config."""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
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
    redact_secrets,
    require_path,
    require_strict_int,
    set_config_value,
    strip_host_brackets,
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


def _http_json(
    cfg: YawConfig,
    method: str,
    path: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    host = strip_host_brackets(cfg.http_host.strip())
    host_hdr = f"[{host}]:{cfg.http_port}" if ":" in host else f"{host}:{cfg.http_port}"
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


def _redact_status_payload(data: dict[str, Any], api_key: str) -> dict[str, Any]:
    raw_err, raw_sync, raw_pid = data.get("last_error"), data.get("last_sync_at"), data.get("pid")
    err = redact_secrets(str(raw_err), api_key) if raw_err else None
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
                return _redact_status_payload(data, cfg.api_key)
        except OSError, http.client.HTTPException, json.JSONDecodeError:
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
                return redact_secrets(str(st["last_error"]), cfg.api_key)
    err_tail = _read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
    if exc is None:
        return redact_secrets(err_tail or "Daemon readiness failed.", cfg.api_key)
    probe_err = f"{type(exc).__name__}: {exc}"
    return redact_secrets(
        f"{err_tail} ({probe_err})" if err_tail else f"Daemon readiness probe failed ({probe_err})", cfg.api_key
    )


def _await_daemon_ready(cfg: YawConfig, stderr_log: Path) -> dict[str, Any]:
    code, ready_body = _http_json(cfg, "GET", "/readyz?wait=30", timeout=35.0)
    if code != 200:
        raise YawRuntimeError("NOT_READY", _startup_failure_detail(cfg, stderr_log) or str(ready_body))
    st_code, st_body = _http_json(cfg, "GET", "/status", timeout=5.0)
    if st_code != 200 or not st_body:
        raise YawRuntimeError("NOT_READY", "Daemon status endpoint did not return a status payload.")
    return _redact_status_payload(st_body, cfg.api_key)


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


def _redact_config_value(key: str | None, val: Any) -> Any:
    if isinstance(val, dict):
        return {k: ("[REDACTED]" if k == "api_key" and v else v) for k, v in val.items()}
    if key is not None and key.strip().split(".")[-1] == "api_key" and val:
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
    sub.add_parser("lint", parents=[common], help="Verify wiki cards against physical disk fingerprints")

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


def _dispatch_command(args: argparse.Namespace, config_path: Path | None, err_ctx: dict[str, str]) -> tuple[Any, str]:
    if args.command == "config":
        if args.config_cmd == "show" or (args.config_cmd == "get" and args.key is None):
            data = _redact_config_value(None, get_config_value(config_path))
            return data, "\n".join([f"{k} = {v}" for k, v in data.items()])
        if args.config_cmd == "get":
            val = _redact_config_value(args.key, get_config_value(config_path, args.key))
            return {"key": args.key, "value": val}, (val if isinstance(val, str) else json.dumps(val))
        resolved_key, parsed_val = set_config_value(args.key, args.value, config_path)
        display_val = _redact_config_value(resolved_key, parsed_val)
        return {"key": resolved_key, "value": display_val}, f"{resolved_key} = {display_val}"
    cfg = load_config(config_path)
    err_ctx["api_key"] = cfg.api_key
    if args.command == "daemon":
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
    if args.command in ("recall", "qa"):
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
    if args.command == "lint":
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

    raw_cfg = getattr(args, "config", None)
    config_path = Path(raw_cfg) if raw_cfg is not None else None
    json_out = bool(getattr(args, "json", False))
    pending_secret = ""
    if (
        args.command == "config"
        and getattr(args, "config_cmd", None) == "set"
        and str(getattr(args, "key", "")).strip().split(".")[-1] == "api_key"
    ):
        pending_secret = str(getattr(args, "value", ""))
    err_ctx: dict[str, str] = {"api_key": ""}

    try:
        with contextlib.redirect_stdout(sys.stderr) if json_out else contextlib.nullcontext():
            payload, text = _dispatch_command(args, config_path, err_ctx)
        print(json.dumps(payload, indent=2, allow_nan=False) if json_out else text)
        return 1 if args.command == "lint" and not bool(payload.get("ok", False)) else 0
    except (YawRuntimeError, ValueError, KeyError, FileNotFoundError, OSError, http.client.HTTPException) as exc:
        err_key = err_ctx["api_key"]
        if args.command == "config":
            with contextlib.suppress(YawRuntimeError, ValueError, FileNotFoundError, OSError):
                err_key = load_config(config_path).api_key
        msg = redact_secrets(str(exc), err_key)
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
