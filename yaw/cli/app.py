"""Unified YAW CLI parser, command dispatchers, and signal-safe entrypoint."""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType
from typing import Any, override

from yaw.cli.commands import (
    cmd_doctor,
    cmd_hooks_install,
    cmd_init,
    format_consolidate_text,
    format_heal_text,
    format_lint_text,
    require_non_empty_str,
)
from yaw.cli.daemon import daemon_post_json, daemon_start, daemon_status, daemon_stop
from yaw.cli.ingest import cmd_ingest
from yaw.cli.proc import get_kernel32
from yaw.core import (
    YawConfig,
    YawRuntimeError,
    get_config_value,
    load_config,
    redact_secrets,
    require_strict_int,
    set_config_value,
)

_console_handlers: list[Any] = []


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

    p_consolidate = sub.add_parser(
        "consolidate", parents=[common], help="Inspect or queue PMI blind-spot wiki consolidation"
    )
    p_consolidate.add_argument("--max-cards", type=int, default=5, help="Maximum blind-spot pairs to inspect or queue")
    p_consolidate.add_argument(
        "--apply", action="store_true", default=False, help="Queue Scout synthesis cards for blind spots"
    )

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
        payload = daemon_start(cfg, config_path)
    elif args.daemon_cmd == "stop":
        payload = daemon_stop(cfg)
    else:
        payload = daemon_status(cfg)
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
        clean_q = require_non_empty_str(args.query, "query")
        require_strict_int(args.top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
        payload = daemon_post_json(cfg, "/_internal/recall", {"query": clean_q, "top_k": args.top_k}, timeout=60.0)
        return payload, format_recall_text(payload)
    payload = daemon_post_json(
        cfg, "/_internal/qa", {"question": require_non_empty_str(args.question, "question")}, timeout=300.0
    )
    cites = format_recall_text({"results": payload["citations"]}) if payload["citations"] else ""
    return payload, f"{payload['answer']}\n\n{cites}" if cites else payload["answer"]


def _dispatch_lint_command(args: argparse.Namespace, cfg: YawConfig) -> tuple[Any, str]:
    if bool(args.heal):
        require_strict_int(args.max_cards, "lint(): max_cards", min_value=1)
        payload = daemon_post_json(cfg, "/_internal/heal", {"max_cards": args.max_cards}, timeout=60.0)
        return payload, format_heal_text(payload)
    from yaw.wiki import lint_wiki

    payload = lint_wiki(cfg).to_dict()
    return payload, format_lint_text(payload)


def _dispatch_consolidate_command(args: argparse.Namespace, cfg: YawConfig) -> tuple[Any, str]:
    require_strict_int(args.max_cards, "consolidate(): max_cards", min_value=1)
    payload = daemon_post_json(
        cfg,
        "/_internal/consolidate",
        {"max_cards": args.max_cards, "apply": bool(args.apply)},
        timeout=60.0,
    )
    return payload, format_consolidate_text(payload)


def _dispatch_optimize_command(args: argparse.Namespace, cfg: YawConfig) -> tuple[Any, str]:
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


_CFG_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace, YawConfig, Path | None], tuple[Any, str]]] = {
    "doctor": lambda _args, cfg, config_path: cmd_doctor(cfg, config_path),
    "hooks": lambda args, cfg, _config_path: cmd_hooks_install(args, cfg),
    "ingest": lambda args, cfg, _config_path: cmd_ingest(args, cfg),
    "daemon": _dispatch_daemon_command,
    "recall": lambda args, cfg, _config_path: _dispatch_query_command(args, cfg),
    "qa": lambda args, cfg, _config_path: _dispatch_query_command(args, cfg),
    "lint": lambda args, cfg, _config_path: _dispatch_lint_command(args, cfg),
    "consolidate": lambda args, cfg, _config_path: _dispatch_consolidate_command(args, cfg),
    "optimize": lambda args, cfg, _config_path: _dispatch_optimize_command(args, cfg),
}


def _dispatch_command(args: argparse.Namespace, config_path: Path | None, err_ctx: dict[str, str]) -> tuple[Any, str]:
    if args.command == "init":
        return cmd_init(args, config_path)
    if args.command == "config":
        return _dispatch_config_command(args, config_path)
    cfg = load_config(config_path)
    err_ctx["api_key"] = cfg.api_key
    err_ctx["auth_token"] = cfg.auth_token
    return _CFG_COMMAND_HANDLERS[args.command](args, cfg, config_path)


def _pending_config_secret(args: argparse.Namespace) -> str:
    if args.command != "config" or getattr(args, "config_cmd", None) != "set":
        return ""
    if str(getattr(args, "key", "")).strip().split(".")[-1] not in ("api_key", "auth_token"):
        return ""
    return str(getattr(args, "value", ""))


def _exit_code_for_result(args: argparse.Namespace, payload: Any) -> int:
    if args.command == "lint":
        if bool(getattr(args, "heal", False)):
            return 0 if (bool(payload.get("ok", False)) or bool(payload.get("queued"))) else 1
        return 0 if bool(payload.get("ok", False)) else 1
    if args.command == "doctor":
        return 0 if bool(payload.get("ok", False)) else 1
    return 0


def _format_cli_error(
    exc: Exception,
    args: argparse.Namespace,
    config_path: Path | None,
    err_ctx: dict[str, str],
    pending_secret: str,
) -> str:
    err_key, err_auth = err_ctx["api_key"], err_ctx["auth_token"]
    if args.command == "config":
        with contextlib.suppress(YawRuntimeError, ValueError, FileNotFoundError, OSError):
            loaded_err_cfg = load_config(config_path)
            err_key, err_auth = loaded_err_cfg.api_key, loaded_err_cfg.auth_token
    msg = redact_secrets(str(exc), err_key, err_auth)
    if pending_secret:
        msg = redact_secrets(msg, pending_secret)
        if (escaped := repr(pending_secret)[1:-1]) != pending_secret:
            msg = redact_secrets(msg, escaped)
    return msg


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, dispatch commands, and map errors to structured exit codes."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2

    raw_cfg = getattr(args, "config", None)
    config_path = Path(raw_cfg) if raw_cfg is not None else None
    if args.command == "hooks" and args.hooks_cmd == "run":
        from yaw.runtime import run_session_hook

        return run_session_hook(config_path=config_path)

    json_out = bool(getattr(args, "json", False))
    pending_secret = _pending_config_secret(args)
    err_ctx: dict[str, str] = {"api_key": "", "auth_token": ""}

    try:
        with contextlib.redirect_stdout(sys.stderr) if json_out else contextlib.nullcontext():
            payload, text = _dispatch_command(args, config_path, err_ctx)
        print(json.dumps(payload, indent=2, allow_nan=False) if json_out else text)
        return _exit_code_for_result(args, payload)
    except (YawRuntimeError, ValueError, KeyError, FileNotFoundError, OSError, http.client.HTTPException) as exc:
        msg = _format_cli_error(exc, args, config_path, err_ctx, pending_secret)
        sys.stderr.write((json.dumps({"error": msg}) if json_out else msg) + "\n")
        return 1


def _install_win32_console_handler(interrupted_signals: list[int], console_signals: list[int]) -> None:
    if (k32 := get_kernel32()) is None:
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
    if _console_handlers and (k32 := get_kernel32()) is not None:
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
