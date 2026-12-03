"""CLI subcommand handlers (`init`, `doctor`, `hooks install`, and lint/heal formatters)."""

from __future__ import annotations

import argparse
import base64
import contextlib
import http.client
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from yaw.cli.http_client import connect_host_and_header, http_json, parse_mcp_sse_or_json, probe_http_json_url
from yaw.core import YawConfig, YawRuntimeError, load_config, redact_secrets, require_path, write_text_atomic

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLAMACPP_URL = "http://127.0.0.1:8888"
HOOK_COMMAND = "yaw hooks run"
_EMBED_MODEL_HINTS = ("embed", "bge", "minilm", "nomic", "e5")
_HOOK_TARGET_DEFAULTS: dict[str, str] = {
    "claude-code": ".claude/settings.json",
    "cursor": ".cursor/hooks.json",
    "codex": ".codex/hooks.json",
    "opencode": ".opencode/hooks.json",
    "generic": ".yaw/hooks.json",
}


def require_non_empty_str(val: str, name: str) -> str:
    """Validate a non-empty stripped string or raise `INVALID_INPUT`."""
    if not isinstance(val, str) or not (clean := val.strip()):
        raise YawRuntimeError("INVALID_INPUT", f"{name} must be a non-empty string.")
    return clean


def format_lint_text(report: dict[str, Any]) -> str:
    """Format a `yaw lint` report dict as human-readable text."""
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


def format_heal_text(report: dict[str, Any]) -> str:
    """Format a `yaw lint --heal` report dict as human-readable text."""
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


def format_consolidate_text(report: dict[str, Any]) -> str:
    """Format a `yaw consolidate` report dict as human-readable text."""
    blindspots = report.get("blindspots") or ()
    queued = report.get("queued") or ()
    skipped = report.get("skipped") or ()
    mode = "apply" if report.get("apply") else "dry-run"
    lines = [f"consolidate ({mode}): {len(blindspots)} blind spot(s), {len(queued)} queued, {len(skipped)} skipped."]
    lines.extend(
        f"- {item.get('doc_a', '')} <-> {item.get('doc_b', '')} "
        f"(pmi={float(item.get('pmi_score', 0.0)):.4f}, seeds={len(item.get('seed_chunk_ids') or ())})"
        for item in blindspots
        if isinstance(item, dict)
    )
    if queued:
        lines.append(f"queued: {', '.join(str(x) for x in queued)}")
    if skipped:
        lines.append(f"skipped: {', '.join(str(x) for x in skipped)}")
    return "\n".join(lines)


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
    ollama_root = (ollama_url or DEFAULT_OLLAMA_URL).rstrip("/")
    st_ol, data_ol, _ = probe_http_json_url(f"{ollama_root}/api/tags", timeout=1.0)
    if st_ol == 200 and isinstance(data_ol, dict):
        raw_models = data_ol.get("models")
        names = [
            str(m.get("name") or m.get("model") or "")
            for m in (raw_models if isinstance(raw_models, list) else ())
            if isinstance(m, dict)
        ]
        embed, qa = _pick_models(names)
        return "ollama", f"{ollama_root}/v1", embed, qa

    llama_root = (llamacpp_url or DEFAULT_LLAMACPP_URL).rstrip("/")
    st_lc, data_lc, _ = probe_http_json_url(f"{llama_root}/v1/models", timeout=1.0)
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


def cmd_init(args: argparse.Namespace, config_path: Path | None) -> tuple[dict[str, Any], str]:
    """Execute `yaw init` to create `yaw.toml` and `.yaw` workspace directories."""
    toml_path = (config_path if config_path is not None else Path.cwd() / "yaw.toml").resolve()
    existed = toml_path.exists()
    if existed and not bool(args.force):
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Configuration file already exists: {toml_path} (pass --force to overwrite).",
        )
    ws = toml_path.parent
    corpus_val = require_non_empty_str(str(args.corpus), "corpus")
    detected, det_url, det_embed, det_qa = _detect_inference_defaults()
    base_url = require_non_empty_str(args.base_url, "base-url") if args.base_url is not None else det_url
    embedding_model = (
        require_non_empty_str(args.embedding_model, "embedding-model")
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
    yaw_gitignore = ws / ".yaw" / ".gitignore"
    if not yaw_gitignore.is_file():
        write_text_atomic(yaw_gitignore, "*\n", newline="\n")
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
    st_m, data_m, err_m = probe_http_json_url(f"{base}/models", headers=headers, timeout=3.0)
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

    st_e, data_e, err_e = probe_http_json_url(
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
        h_code, _ = http_json(cfg, "GET", "/healthz", timeout=2.0)
        r_code, r_data = http_json(cfg, "GET", "/readyz", timeout=2.0)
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

    host, host_hdr = connect_host_and_header(cfg)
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
        msg = parse_mcp_sse_or_json(raw, ctype)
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


def cmd_doctor(cfg: YawConfig, config_path: Path | None) -> tuple[dict[str, Any], str]:
    """Execute `yaw doctor` across inference, embeddings, SQLite, daemon, and MCP."""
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
    cmd = HOOK_COMMAND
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


def cmd_hooks_install(args: argparse.Namespace, cfg: YawConfig) -> tuple[dict[str, Any], str]:
    """Execute `yaw hooks install` for the selected agent harness."""
    target = str(args.target)
    default_rel = _HOOK_TARGET_DEFAULTS[target]
    out_path = Path(args.output).resolve() if args.output is not None else (cfg.workspace_root / default_rel).resolve()
    _, host_hdr = connect_host_and_header(cfg)
    mcp_url = f"http://{host_hdr}{cfg.http_path}"
    manifest = _build_hook_manifest(target, mcp_url, existing_path=None if args.dry_run else out_path)
    rendered = json.dumps(manifest, indent=2) + "\n"
    if not bool(args.dry_run):
        write_text_atomic(out_path, rendered, newline="\n")
    payload = {
        "target": target,
        "output_path": str(out_path),
        "hook_command": HOOK_COMMAND,
        "mcp_url": mcp_url,
        "dry_run": bool(args.dry_run),
        "written": not bool(args.dry_run),
        "manifest": manifest,
    }
    action = "Dry-run" if args.dry_run else "Installed"
    return payload, f"{action} {target} hook manifest at {out_path} -> {HOOK_COMMAND}"
