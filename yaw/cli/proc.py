"""OS process wait handles, daemon FileLock probes, subprocess spawn, and sentinel waiting."""

from __future__ import annotations

import contextlib
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from yaw.core import ErrorCode, YawConfig, YawRuntimeError, require_path

_kernel32_box: list[Any] = []


def get_kernel32() -> Any:
    """Return cached kernel32 WinDLL bindings on Windows, or None elsewhere."""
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


def is_lock_held(lock_path: Path) -> bool:
    """Return True if the daemon FileLock at `lock_path` is currently held."""
    if not lock_path.exists():
        return False
    if (probe := _acquire_probe_lock(lock_path, timeout=0)) is None:
        return True
    probe.release()
    return False


def open_kqueue_wait_handle(pid: int) -> tuple[str, Any] | None:
    """Open a BSD/macOS kqueue EVFILT_PROC handle for `pid`, if supported."""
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


def open_process_wait_handle(pid: int | None) -> tuple[str, Any] | None:
    """Open an OS-specific process wait handle for `pid` or return `None`."""
    if pid is None or pid <= 0:
        return None
    ipid = int(pid)
    if (k32 := get_kernel32()) is not None:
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
    return open_kqueue_wait_handle(ipid) or ("pid", ipid)


def close_process_wait_handle(handle_info: tuple[str, Any] | None) -> None:
    """Close an opened process wait handle safely."""
    if handle_info is None:
        return
    kind, val = handle_info
    with contextlib.suppress(OSError):
        if kind == "win32" and (k32 := get_kernel32()) is not None:
            k32.CloseHandle(val)
        elif kind == "pidfd":
            os.close(val)
        elif kind == "kqueue":
            val.close()


def probe_pid_exited(pid: int) -> bool:
    """Return True when `pid` is confirmed to have exited."""
    if os.name == "nt":
        info = open_process_wait_handle(pid)
        return False if info is None else wait_process_handle(info, timeout=0.0)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def wait_process_handle(handle_info: tuple[str, Any] | None, *, timeout: float) -> bool:
    """Wait up to `timeout` seconds for `handle_info` to signal exit."""
    if handle_info is None:
        return False
    if handle_info[0] == "exited":
        return True
    kind, val = handle_info
    if kind == "pid":
        return probe_pid_exited(int(val))
    tmo = max(0.0, timeout)
    try:
        if kind == "win32" and (k32 := get_kernel32()) is not None:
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
        close_process_wait_handle(handle_info)


def wait_lock_release(lock_path: Path, *, timeout: float) -> None:
    """Block up to `timeout` seconds for `lock_path` to be released or raise BUSY."""
    if not is_lock_held(lock_path):
        return
    if (probe := _acquire_probe_lock(lock_path, timeout=timeout)) is None:
        raise YawRuntimeError("BUSY", "Timed out waiting for daemon lock release.")
    probe.release()


def read_text_if_file(path: Path, *, encoding: str = "utf-8", errors: str = "strict") -> str:
    """Read stripped file contents if `path` is a regular file, else empty string."""
    return path.read_text(encoding=encoding, errors=errors).strip() if path.is_file() else ""


def spawn_daemon_process(cfg: YawConfig, config_path: Path | None) -> tuple[subprocess.Popen[str], Path]:
    """Spawn a detached `yaw daemon run` subprocess with piped stdout sentinel."""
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


def _wait_sentinel_lines(
    proc: subprocess.Popen[str], stdout: Any, timeout: float
) -> tuple[bool, bool, threading.Thread]:
    line_queue: queue.Queue[str | None] = queue.Queue()

    def _read_stdout() -> None:
        try:
            for raw_line in stdout:
                line_queue.put(raw_line)
                if raw_line.strip() == "YAW_LISTENING":
                    return
        except (OSError, ValueError):
            pass
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=_read_stdout, name="yaw-daemon-sentinel", daemon=True)
    reader.start()
    if timeout <= 0.0 and proc.poll() is not None:
        reader.join(timeout=0.05)
    deadline = time.monotonic() + max(0.0, timeout)
    did_brief_poll = False
    while True:
        try:
            item = line_queue.get_nowait()
        except queue.Empty:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                if timeout <= 0.0 and not did_brief_poll:
                    did_brief_poll = True
                    try:
                        item = line_queue.get(timeout=0.05)
                    except queue.Empty:
                        return False, True, reader
                else:
                    return False, True, reader
            else:
                try:
                    item = line_queue.get(timeout=remaining)
                except queue.Empty:
                    return False, True, reader
        if item is None:
            return False, False, reader
        if item.strip() == "YAW_LISTENING":
            return True, False, reader


def _close_sentinel_pipe(proc: subprocess.Popen[str], reader: threading.Thread | None, join_timeout: float) -> None:
    if reader is not None:
        reader.join(timeout=join_timeout)
    if proc.stdout is not None and (reader is None or not reader.is_alive()):
        with contextlib.suppress(OSError, ValueError):
            proc.stdout.close()


def await_listening_sentinel(proc: subprocess.Popen[str], stderr_log: Path, *, timeout: float = 30.0) -> None:
    """Wait for `YAW_LISTENING` on `proc.stdout` within `timeout` seconds or terminate and raise."""
    saw_listening, timed_out, reader = (
        _wait_sentinel_lines(proc, proc.stdout, timeout) if proc.stdout is not None else (False, False, None)
    )
    if saw_listening:
        _close_sentinel_pipe(proc, reader, 0.05)
        return

    if timed_out:
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=2.0)
        _close_sentinel_pipe(proc, reader, 1.0)
        err_tail = read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
        raise YawRuntimeError(
            "NOT_READY",
            f"Timed out after {timeout:.1f}s waiting for daemon listening sentinel: {err_tail or 'no stderr'}",
        )

    _close_sentinel_pipe(proc, reader, 1.0)
    try:
        rc = proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait(timeout=2.0)
    err_tail = read_text_if_file(stderr_log, encoding="utf-8", errors="replace")
    code: ErrorCode = "BUSY" if "[BUSY]" in err_tail else "NOT_READY"
    raise YawRuntimeError(code, f"Daemon exited before listening (code={rc}): {err_tail or 'no stderr'}")
