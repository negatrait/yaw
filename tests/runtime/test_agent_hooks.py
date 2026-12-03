"""Real-subprocess and live Streamable HTTP MCP tests for the .agents/plugins/yaw workspace plugin."""

from __future__ import annotations

import contextlib
import http.server
import importlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, override

import pytest
import uvicorn
import yaml

from tests.runtime.runtime_helpers import seed_corpus_dir
from tests.wire_replay import free_port, topic_embed
from yaw.mcp_server import create_mcp_app
from yaw.runtime import runtime_lifespan

_HOOK_SRV_DOCS: dict[str, str] = {
    "apollo.md": (
        "# Apollo 11 Guidance\n"
        "Apollo 11 orbital booster calibration valve operates at 42 bar nominal.\n"
        "Neil Armstrong commanded the Apollo 11 lunar descent.\n"
    ),
    "booster.md": "# Booster Telemetry\nOrbital booster telemetry verifies stage separation pressure at 42 bar.\n",
    "apollo_aux1.md": "# Apollo Propellant\nApollo 11 orbital booster propellant manifold nominal purge log.\n",
    "apollo_aux2.md": "# Apollo Igniter\nApollo 11 orbital booster igniter calibration telemetry check.\n",
    "cryo.md": "# Quantum Cryo Valve\nQuantum Cryo Valve maintains superfluid helium at 1.9 Kelvin.\n",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = PROJECT_ROOT / ".agents" / "plugins" / "yaw"
PLUGIN_JSON_PATH = PLUGIN_DIR / "plugin.json"
MCP_CONFIG_PATH = PLUGIN_DIR / "mcp_config.json"
HOOKS_JSON_PATH = PLUGIN_DIR / "hooks.json"
HOOK_SCRIPT_PATH = PLUGIN_DIR / "hooks" / "yaw_session_hook.py"
SKILL_MD_PATH = PLUGIN_DIR / "skills" / "yaw" / "SKILL.md"

_HYGIENE_RE = re.compile(
    "("
    + "|".join(
        (
            r"C:\\" + r"Users\\",
            r"/ho" + r"me/",
            r"file://" + r"/(?:[A-Za-z]:|Users/|ho" + r"me/)",
            "UN" + "SLOTH_STUDIO",
            r"AppData\\Local\\" + "GitHubDesktop",
            r"\." + "gem" + "ini",
            "anti" + "gravity",
            "un" + "sloth",
        )
    )
    + ")",
    re.IGNORECASE,
)


def _load_hook_module() -> Any:
    return importlib.import_module("yaw.runtime.session_hook")


def _run_raw_hook_subprocess(
    raw_stdin: bytes,
    *,
    env_extra: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    if env_extra is not None:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "hooks/yaw_session_hook.py"],
        input=raw_stdin,
        capture_output=True,
        cwd=str(PLUGIN_DIR),
        env=env,
        timeout=15,
        check=check,
    )


def _run_hook_subprocess(payload: dict[str, Any], *, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    proc = _run_raw_hook_subprocess(json.dumps(payload).encode("utf-8"), env_extra=env_extra, check=True)
    return json.loads(proc.stdout.decode("utf-8"))


def _run_cli_hook_subprocess(
    payload: dict[str, Any], *, cwd: Path, env_extra: dict[str, str] | None = None
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_extra is not None:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-m", "yaw", "hooks", "run"],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        cwd=str(cwd),
        env=env,
        timeout=15,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def _run_raw_hook_in_proc(raw_stdin: bytes, *, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    mod = _load_hook_module()
    saved_env = {k: os.environ.get(k) for k in (env_extra or {})}
    if env_extra is not None:
        os.environ.update(env_extra)
    saved_stdin, saved_stdout = sys.stdin, sys.stdout
    buf_out = io.StringIO()
    sys.stdin = io.TextIOWrapper(io.BytesIO(raw_stdin), encoding="utf-8", errors="replace")
    sys.stdout = buf_out
    try:
        rc = mod.run_session_hook()
        assert rc == 0
    finally:
        sys.stdin, sys.stdout = saved_stdin, saved_stdout
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    return json.loads(buf_out.getvalue())


def _run_hook_in_proc(payload: dict[str, Any], *, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    return _run_raw_hook_in_proc(json.dumps(payload).encode("utf-8"), env_extra=env_extra)


@contextlib.contextmanager
def _start_live_mcp_server(tmp_path: Path) -> Generator[tuple[str, Path, Path]]:
    cfg = seed_corpus_dir(
        tmp_path,
        _HOOK_SRV_DOCS,
        raw_root_enabled=True,
        qa_model="",
        chunk_size=600,
        chunk_overlap=20,
        min_chunk_size=10,
    )
    assert cfg.wiki_root is not None and cfg.raw_root is not None

    port = free_port()
    _, app = create_mcp_app(
        runtime_lifespan_factory=lambda ready_e: runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None, ready_evt=ready_e
        ),
        http_path=cfg.http_path,
    )
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="on"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20.0
        while not srv.started:
            assert time.monotonic() < deadline, "Live test MCP server failed to start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}{cfg.http_path}", cfg.wiki_root, cfg.raw_root
    finally:
        srv.should_exit = True
        thread.join(timeout=10.0)


@pytest.fixture(scope="module")
def _live_hook_mcp_server(tmp_path_factory: pytest.TempPathFactory) -> Generator[tuple[str, Path, Path]]:
    with _start_live_mcp_server(tmp_path_factory.mktemp("hook_srv")) as info:
        yield info


def test_workspace_plugin_manifest_mcp_hooks_skill_and_hygiene(tmp_path: Path) -> None:
    plugin_meta = json.loads(PLUGIN_JSON_PATH.read_text(encoding="utf-8"))
    assert plugin_meta.get("name") == "yaw"
    assert isinstance(plugin_meta.get("disabled", False), bool)

    mcp_cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    assert mcp_cfg == {"mcpServers": {"yaw": {"url": "http://127.0.0.1:13306/mcp"}}}

    hooks_data = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
    hook_cfg = hooks_data["yaw-librarian"]
    assert hook_cfg["enabled"] is True
    for event, expected_timeout in (("SessionStart", 10), ("PreInvocation", 10), ("Stop", 15)):
        handlers = hook_cfg[event]
        assert isinstance(handlers, list) and len(handlers) == 1
        assert handlers[0]["type"] == "command"
        assert handlers[0]["timeout"] == expected_timeout
        cmd = handlers[0]["command"]
        assert "hooks/yaw_session_hook.py" in cmd
        assert not Path(cmd).is_absolute()
        assert (PLUGIN_DIR / "hooks" / "yaw_session_hook.py").is_file()

    skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
    assert skill_text.startswith("---\n")
    end_idx = skill_text.find("\n---\n", 4)
    assert end_idx != -1
    skill_meta = yaml.safe_load(skill_text[4:end_idx])
    assert skill_meta["name"] == "yaw"
    assert 1 <= len(str(skill_meta["description"]).split()) <= 60

    assert not (PROJECT_ROOT / ".agents" / "hooks.json").exists()
    assert not (PROJECT_ROOT / ".agents" / "hooks").exists()
    assert not (PROJECT_ROOT / ".agents" / "skills" / "yaw").exists()

    for path in (
        PLUGIN_JSON_PATH,
        MCP_CONFIG_PATH,
        HOOKS_JSON_PATH,
        HOOK_SCRIPT_PATH,
        SKILL_MD_PATH,
        PROJECT_ROOT / "yaw" / "runtime" / "session_hook.py",
    ):
        text = path.read_text(encoding="utf-8")
        assert _HYGIENE_RE.search(text) is None, f"Rule 15 hygiene leak in {path}"

    wrapper_text = HOOK_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "yaw.runtime.session_hook" in wrapper_text
    assert "mcp_config.json" in wrapper_text
    assert len(wrapper_text.splitlines()) <= 25

    mod = _load_hook_module()
    old_env = {k: os.environ.pop(k, None) for k in ("YAW_MCP_URL", "YAW_HTTP_HOST", "YAW_HTTP_PORT")}
    try:
        assert mod._resolve_mcp_url() == "http://127.0.0.1:13306/mcp"
        assert mod._resolve_mcp_url(MCP_CONFIG_PATH) == "http://127.0.0.1:13306/mcp"
        os.environ["YAW_HTTP_HOST"] = "localhost"
        os.environ["YAW_HTTP_PORT"] = "19999"
        assert mod._resolve_mcp_url(tmp_path / "missing_mcp_config.json") == "http://localhost:19999/mcp"
        os.environ["YAW_MCP_URL"] = "http://127.0.0.1:24444/mcp"
        assert mod._resolve_mcp_url() == "http://127.0.0.1:24444/mcp"
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_hooks_end_to_end_over_live_streamable_http_mcp_and_offline_fail_open(
    tmp_path: Path, _live_hook_mcp_server: tuple[str, Path, Path]
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "role": "user",
                        "content": (
                            'Inspect api_key=sk-secret-1234567890, {"api_key": "custom-secret-123"}, '
                            'api_key="toml secret 456", password = \'hunter2\', token: "tok-xyz-999"'
                        ),
                    }
                ),
                json.dumps(
                    {
                        "role": "assistant",
                        "content": (
                            "Checked Apollo 11 orbital booster calibration across all primary telemetry valves "
                            "and confirmed nominal 42 bar baseline pressure."
                        ),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    container_cwd = tmp_path / "container_ws"
    container_cwd.mkdir()
    plugin_data = tmp_path / "plugin_data"

    mcp_url, server_wiki_root, server_raw_root = _live_hook_mcp_server
    env_live = {"YAW_MCP_URL": mcp_url, "PLUGIN_DATA": str(plugin_data)}

    # 1. SessionStart reads yaw://status over JSON-RPC MCP
    out_start = _run_hook_subprocess(
        {"hookEventName": "SessionStart", "conversationId": "conv-123"},
        env_extra=env_live,
    )
    start_msg = out_start["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "5 chunks indexed" in start_msg and "0 wiki cards" in start_msg and "0 raw docs" in start_msg
    assert "recall/expand_neighbors/read_chunk/write" in start_msg

    # 2. PreInvocation runs on user turns only (invocationNum == 0), deduplicating seen chunk_ids in SQLite WAL
    out_pre0 = _run_hook_subprocess(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-dedup",
            "invocationNum": 0,
            "lastUserInput": "Check Apollo 11 orbital booster calibration api_key=sk-secret-99999999",
        },
        env_extra=env_live,
    )
    pre_msg = out_pre0["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[chunk_id=" in pre_msg
    assert "log_bf=" not in pre_msg
    assert "Pursuit telemetry:" not in pre_msg
    assert "apollo.md" in pre_msg
    assert "sk-secret-99999999" not in pre_msg
    assert len(pre_msg) <= 6000
    db_path = plugin_data / "hook_state.db"
    assert db_path.is_file()

    # Repeating same query on invocationNum=0 yields {} via SQLite dedup
    assert (
        _run_hook_in_proc(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-dedup",
                "invocationNum": 0,
                "lastUserInput": "Check Apollo 11 orbital booster calibration",
            },
            env_extra=env_live,
        )
        == {}
    )

    # Intermediate agent tool rounds (invocationNum >= 1) stay silent even with new assistant transcript entries
    with transcript.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "role": "assistant",
                    "thinking": "Need specs for Quantum Cryo Valve superfluid helium operating temperature",
                    "tool_calls": [{"name": "search_code", "arguments": {"query": "Quantum Cryo Valve"}}],
                }
            )
            + "\n"
        )
    for mid_inv in (1, 2):
        assert (
            _run_hook_in_proc(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "conv-dedup",
                    "invocationNum": mid_inv,
                    "transcriptPath": str(transcript),
                    "lastUserInput": "Apollo 11 lunar descent",
                },
                env_extra=env_live,
            )
            == {}
        )

    # New unseen topic on user turn (invocationNum=0) injects cryo.md without repeating seen apollo.md
    out_pre_user2 = _run_hook_in_proc(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-dedup",
            "invocationNum": 0,
            "lastUserInput": "Need specs for Quantum Cryo Valve superfluid helium operating temperature",
        },
        env_extra=env_live,
    )
    pre_user2_msg = out_pre_user2["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "cryo.md" in pre_user2_msg
    assert "apollo.md" not in pre_user2_msg

    # Fresh conversationId receives Apollo chunks cleanly
    out_pre_omitted = _run_hook_in_proc(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-fresh",
            "lastUserInput": "Apollo 11 lunar descent",
        },
        env_extra=env_live,
    )
    assert "apollo.md" in out_pre_omitted["injectSteps"][0]["systemMessage"]["systemMessage"]

    assert (
        _run_hook_in_proc(
            {"hookEventName": "PreInvocation", "invocationNum": 0, "lastUserInput": "short"},
            env_extra=env_live,
        )
        == {}
    )

    # 3. Stop writes session note strictly via MCP write(target="raw", wait_for_sync=False)
    out_stop = _run_hook_subprocess(
        {
            "hookEventName": "Stop",
            "conversationId": "conv/abc-123",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "cwd": str(container_cwd),
            "transcriptPath": str(transcript),
            "lastUserInput": "fallback",
        },
        env_extra=env_live,
    )
    assert out_stop == {"decision": "allow"}
    assert not (container_cwd / "wiki").exists()
    assert not (container_cwd / "raw").exists()
    assert not list((server_wiki_root / "sessions").glob("conv-abc-123*.md"))
    note_paths = list((server_raw_root / "sessions").glob("conv-abc-123-*.md"))
    assert len(note_paths) == 1
    note_text = note_paths[0].read_text(encoding="utf-8")
    for leaked in ("sk-secret-1234567890", "custom-secret-123", "toml secret 456", "hunter2", "tok-xyz-999"):
        assert leaked not in note_text
    assert "[REDACTED]" in note_text
    assert "# Session: " in note_text
    assert "## Request" in note_text and "## Outcome" in note_text

    # Empty subagent Stop with assistant-only transcript writes nothing
    sub_transcript = tmp_path / "sub_transcript.jsonl"
    sub_transcript.write_text(json.dumps({"role": "assistant", "content": "critic done"}) + "\n", encoding="utf-8")
    assert _run_hook_in_proc(
        {
            "hookEventName": "Stop",
            "conversationId": "sub-empty",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(sub_transcript),
        },
        env_extra=env_live,
    ) == {"decision": "allow"}
    assert not list((server_raw_root / "sessions").glob("sub-empty*"))

    # Non-terminal or continuationActive stops do not write
    assert _run_hook_in_proc(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-cont",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": True,
            "cwd": str(container_cwd),
            "transcriptPath": str(transcript),
        },
        env_extra=env_live,
    ) == {"decision": "allow"}
    assert not (server_raw_root / "sessions" / "conv-cont.md").exists()

    assert _run_hook_in_proc(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-err",
            "terminationReason": "ERROR",
            "continuationActive": False,
            "cwd": str(container_cwd),
            "transcriptPath": str(transcript),
        },
        env_extra=env_live,
    ) == {"decision": "allow"}
    assert not (server_raw_root / "sessions" / "conv-err.md").exists()

    # Unwritable PLUGIN_DATA (points to existing regular file) fails open gracefully with exit 0
    blocking_file = tmp_path / "blocking_plugin_data_file"
    blocking_file.write_text("not a directory", encoding="utf-8")
    env_bad_db = {"YAW_MCP_URL": mcp_url, "PLUGIN_DATA": str(blocking_file)}
    out_bad_db_pre = _run_hook_in_proc(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-unwritable",
            "invocationNum": 0,
            "lastUserInput": "Apollo 11 lunar descent",
        },
        env_extra=env_bad_db,
    )
    assert "apollo.md" in out_bad_db_pre["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert _run_hook_in_proc(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-unwritable-stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "lastUserInput": "Session summary",
        },
        env_extra=env_bad_db,
    ) == {"decision": "allow"}

    # 4. Offline fail-open over unreachable loopback port & corrupt stdin / invalid UTF-8
    closed_port = free_port()
    env_offline = {"YAW_MCP_URL": f"http://127.0.0.1:{closed_port}/mcp", "PLUGIN_DATA": str(plugin_data)}
    assert _run_hook_in_proc({"hookEventName": "SessionStart"}, env_extra=env_offline) == {}
    assert (
        _run_hook_subprocess(
            {"hookEventName": "PreInvocation", "invocationNum": 0, "lastUserInput": "Apollo 11 lunar descent"},
            env_extra=env_offline,
        )
        == {}
    )
    assert _run_hook_in_proc(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-offline",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "cwd": str(container_cwd),
            "transcriptPath": str(transcript),
        },
        env_extra=env_offline,
    ) == {"decision": "allow"}
    assert not (container_cwd / "wiki").exists()

    proc_utf8 = _run_raw_hook_subprocess(b"\xff\xfe\xfd", env_extra=env_offline, check=True)
    assert json.loads(proc_utf8.stdout.decode("utf-8")) == {}
    for bad_stdin in (b"{not valid json", b"null", b"[]"):
        assert _run_raw_hook_in_proc(bad_stdin, env_extra=env_offline) == {}

    # 5. Verify 7-day SQLite pruning, SSE text/event-stream parsing, and PreInvocation gating
    with contextlib.closing(sqlite3.connect(str(plugin_data / "hook_state.db"))) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
            ("conv-old", 999999, time.time() - 8 * 86400),
        )
        conn.commit()
    old_pd = os.environ.get("PLUGIN_DATA")
    os.environ["PLUGIN_DATA"] = str(plugin_data)
    try:
        mod = _load_hook_module()
        assert mod._seen_chunk_ids("conv-old") == set()
    finally:
        if old_pd is None:
            os.environ.pop("PLUGIN_DATA", None)
        else:
            os.environ["PLUGIN_DATA"] = old_pd

    sse_raw = (
        b'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ignored":true}}\n\n'
        b'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n\n'
    )
    assert mod._parse_jsonrpc_body(sse_raw, "text/event-stream", 2) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"ok": True},
    }
    stale_only_payload = {
        "structuredContent": {
            "log_bf": 1.2,
            "results": [{"chunk_id": 1, "score": 0.9, "stale": True, "text": "old"}],
        }
    }
    low_conf_payload = {
        "structuredContent": {
            "log_bf": 0.0,
            "results": [{"chunk_id": 1, "score": 0.0, "text": "weak"}],
        }
    }
    for gated in (stale_only_payload, low_conf_payload):
        orig_call = mod._mcp_call
        mod._mcp_call = lambda *_a, _ret=gated, **_kw: _ret
        try:
            assert (
                mod._handle_pre_invocation({"hookEventName": "PreInvocation", "lastUserInput": "Apollo 11 query"}) == {}
            )
        finally:
            mod._mcp_call = orig_call

    redacted_samples = mod._redact_text(
        '{"api_key": "custom-secret-123", "tokenizer": "cl100k"} '
        'api_key="toml secret 456" password = \'hunter2\' token: "tok-xyz-999" '
        'OPENAI_API_KEY="env-secret-000"'
    )
    for leaked in ("custom-secret-123", "toml secret 456", "hunter2", "tok-xyz-999", "env-secret-000"):
        assert leaked not in redacted_samples
    assert '"api_key": [REDACTED]' in redacted_samples
    assert '"tokenizer": "cl100k"' in redacted_samples
    assert "api_key=[REDACTED]" in redacted_samples
    assert "password = [REDACTED]" in redacted_samples
    assert "token: [REDACTED]" in redacted_samples
    assert "OPENAI_API_KEY=[REDACTED]" in redacted_samples


def _make_keepalive_mcp_server(
    *, chunked: bool = False
) -> tuple[http.server.ThreadingHTTPServer, list[dict[str, Any]], dict[str, int]]:
    recorded_calls: list[dict[str, Any]] = []
    stats: dict[str, int] = {"tcp_accepts": 0, "http_requests": 0, "deletes": 0}
    session_id = "sess-keepalive-1"

    class _KeepAliveServer(http.server.ThreadingHTTPServer):
        @override
        def get_request(self) -> tuple[Any, Any]:
            conn, addr = super().get_request()
            stats["tcp_accepts"] += 1
            return conn, addr

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def _send_json_or_chunked(self, status: int, body: bytes, ctype: str, sid: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            if sid is not None and sid != "":
                self.send_header("Mcp-Session-Id", sid)
            if chunked and body:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                mid = max(1, len(body) // 2)
                for part in (body[:mid], body[mid:]):
                    self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

        def do_POST(self) -> None:
            stats["http_requests"] += 1
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            if method == "initialize":
                body = json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2025-03-26"}})
                self._send_json_or_chunked(200, body.encode("utf-8"), "application/json", sid=session_id)
                return
            assert self.headers.get("Mcp-Session-Id") == session_id
            if method == "notifications/initialized":
                self._send_json_or_chunked(202, b"", "application/json")
                return
            recorded_calls.append(req)
            recall_result = {
                "structuredContent": {
                    "log_bf": 1.8,
                    "results": [
                        {
                            "chunk_id": 77,
                            "score": 0.91,
                            "stale": False,
                            "text": "Apollo 11 orbital booster calibration valve",
                            "source": {"rel_posix_path": "apollo.md", "start_line": 1, "end_line": 3},
                        }
                    ],
                }
            }
            rpc_resp = {"jsonrpc": "2.0", "id": req["id"], "result": recall_result}
            if chunked:
                sse = f"event: message\ndata: {json.dumps(rpc_resp)}\n\n".encode()
                self._send_json_or_chunked(200, sse, "text/event-stream")
            else:
                self._send_json_or_chunked(200, json.dumps(rpc_resp).encode("utf-8"), "application/json")

        def do_DELETE(self) -> None:
            stats["http_requests"] += 1
            stats["deletes"] += 1
            assert self.headers.get("Mcp-Session-Id") == session_id
            self._send_json_or_chunked(204, b"", "application/json")

    srv = _KeepAliveServer(("127.0.0.1", 0), _Handler)
    return srv, recorded_calls, stats


def test_transcript_tail_seek_large_jsonl_and_utf8_boundary(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    transcript = tmp_path / "large_transcript.jsonl"
    old_user = json.dumps({"role": "user", "content": "OLD_USER_PROMPT_SHOULD_BE_SKIPPED"})
    old_assistant = json.dumps({"role": "assistant", "content": "OLD_ASSISTANT_INTENT_SHOULD_BE_SKIPPED " * 4})
    # Pad older lines cleanly past 256 KiB and place multi-byte UTF-8 across size - 262144
    filler_line = json.dumps({"role": "assistant", "content": "caf\u00e9 " * 60})
    lines: list[str] = [old_user, old_assistant]
    total_bytes = sum(len(line.encode("utf-8")) + 1 for line in lines)
    while total_bytes < 150_000:
        lines.append(filler_line)
        total_bytes += len(filler_line.encode("utf-8")) + 1
    # Ensure a multi-byte UTF-8 line straddles the size - 262144 seek boundary and total > 320 KiB
    boundary_utf8 = json.dumps({"role": "assistant", "content": "\U0001f680\u00e9" * 2000})
    boundary_start = total_bytes
    lines.append(boundary_utf8)
    boundary_end = boundary_start + len(boundary_utf8.encode("utf-8")) + 1
    tail_user = json.dumps({"type": "USER_INPUT", "content": "LATEST_USER_GOAL_PROMPT"})
    tail_tool_only = json.dumps(
        {
            "type": "PLANNER_RESPONSE",
            "thinking": "Inspecting Quantum Cryo Valve telemetry",
            "tool_calls": [{"name": "recall", "arguments": {"query": "Quantum Cryo Valve"}}],
        }
    )
    tail_final = json.dumps(
        {
            "type": "PLANNER_RESPONSE",
            "content": (
                "Verified Quantum Cryo Valve telemetry maintains superfluid helium at 1.9 Kelvin "
                "with zero pressure drift across all stages."
            ),
        }
    )
    tail_pad = json.dumps({"role": "system", "content": "x" * 84_500})
    lines.extend([tail_pad, tail_pad, tail_pad, tail_user, tail_tool_only, tail_final])
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
    file_size = transcript.stat().st_size
    assert file_size > 320 * 1024
    assert boundary_start < file_size - 262144 < boundary_end

    seeks: list[tuple[int, int]] = []
    bytes_read: list[int] = []
    orig_open = Path.open

    class _SpyFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def seek(self, offset: int, whence: int = 0) -> int:
            pos = int(self._inner.seek(offset, whence))
            seeks.append((offset, whence))
            return pos

        def read(self, size: int = -1) -> bytes:
            data = self._inner.read(size)
            assert isinstance(data, bytes)
            bytes_read.append(len(data))
            return data

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    def _spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        fh = orig_open(self, *args, **kwargs)
        return _SpyFile(fh) if self == transcript else fh

    monkeypatch.setattr(Path, "open", _spy_open)
    assert (
        mod._extract_invocation_query(
            {"invocationNum": 3, "transcriptPath": str(transcript), "lastUserInput": "fallback query text"}
        )
        == ""
    )
    assert (
        mod._extract_invocation_query({"invocationNum": 0, "lastUserInput": "User prompt text"}) == "User prompt text"
    )

    turn = mod._extract_completed_turn(transcript, {})
    assert turn is not None
    req_txt, out_txt = turn
    assert req_txt == "LATEST_USER_GOAL_PROMPT"
    assert "superfluid helium at 1.9 Kelvin" in out_txt

    expected_offset = transcript.stat().st_size - 262144
    assert any(whence == 0 and offset == expected_offset for offset, whence in seeks)
    assert all(n <= 262144 for n in bytes_read)


def test_keepalive_http_connection_reuse_and_fast_recall_flag(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    plugin_data = tmp_path / "plugin_data"
    monkeypatch.setenv("PLUGIN_DATA", str(plugin_data))

    for use_chunked in (False, True):
        srv, recorded_calls, stats = _make_keepalive_mcp_server(chunked=use_chunked)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            mcp_url = f"http://127.0.0.1:{srv.server_address[1]}/mcp"
            monkeypatch.setenv("YAW_MCP_URL", mcp_url)
            out = mod._handle_pre_invocation(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": f"conv-keepalive-{use_chunked}",
                    "invocationNum": 0,
                    "lastUserInput": "Check Apollo 11 orbital booster",
                }
            )
            msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
            assert "apollo.md" in msg
            assert stats["tcp_accepts"] == 1
            assert stats["http_requests"] == 4
            assert stats["deletes"] == 1
            assert len(recorded_calls) == 1
            assert recorded_calls[0]["method"] == "tools/call"
            assert recorded_calls[0]["params"] == {
                "name": "recall",
                "arguments": {
                    "query": "Check Apollo 11 orbital booster",
                    "top_k": 4,
                    "fast": True,
                    "max_chars": 1600,
                },
            }
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5.0)

    assert not hasattr(mod, "_is_unsupported_fast_arg")
    call_args: list[dict[str, Any]] = []

    def _error_mcp_call(_url: str, _method: str, params: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        _ = timeout
        call_args.append(params)
        return {"isError": True, "content": [{"type": "text", "text": "fast: unexpected keyword argument"}]}

    monkeypatch.setattr(mod, "_mcp_call", _error_mcp_call)
    assert mod._handle_pre_invocation({"hookEventName": "PreInvocation", "lastUserInput": "Check Apollo 11"}) == {}
    assert call_args == [
        {
            "name": "recall",
            "arguments": {"query": "Check Apollo 11", "top_k": 4, "fast": True, "max_chars": 1600},
        }
    ]


def test_hook_db_single_connection_and_read_fast_path(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    plugin_data = tmp_path / "plugin_data"
    monkeypatch.setenv("PLUGIN_DATA", str(plugin_data))

    srv, _, _ = _make_keepalive_mcp_server(chunked=False)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("YAW_MCP_URL", f"http://127.0.0.1:{srv.server_address[1]}/mcp")

        connect_calls = 0
        sql_log: list[str] = []
        orig_connect = sqlite3.connect

        def _spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            nonlocal connect_calls
            connect_calls += 1
            conn = orig_connect(*args, **kwargs)
            assert isinstance(conn, sqlite3.Connection)
            conn.set_trace_callback(sql_log.append)
            return conn

        monkeypatch.setattr(mod.sqlite3, "connect", _spy_connect)

        # 1. Fresh DB: first PreInvocation writes chunk 77 using ONE connection
        out1 = mod._handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-sqlite-1",
                "invocationNum": 0,
                "lastUserInput": "Check Apollo 11 orbital booster",
            }
        )
        assert "apollo.md" in out1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert connect_calls == 1
        assert any("CREATE TABLE IF NOT EXISTS" in s for s in sql_log)
        assert any("INSERT OR REPLACE INTO seen_injections" in s for s in sql_log)

        # Insert an expired 8-day-old row out-of-band
        with contextlib.closing(orig_connect(str(plugin_data / "hook_state.db"))) as raw_conn:
            raw_conn.execute(
                "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
                ("conv-expired", 8888, time.time() - 8 * 86400),
            )
            raw_conn.commit()

        # 2. Existing DB dedup hit: ONE connection, NO DDL, NO DELETE retention, NO INSERT, NO WAL pragma
        connect_calls = 0
        sql_log.clear()
        out2 = mod._handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-sqlite-1",
                "invocationNum": 0,
                "lastUserInput": "Check Apollo 11 orbital booster",
            }
        )
        assert out2 == {}
        assert connect_calls == 1
        assert any("SELECT chunk_id FROM seen_injections" in s for s in sql_log)
        assert not any("CREATE TABLE" in s for s in sql_log)
        assert not any("DELETE FROM" in s for s in sql_log)
        assert not any("INSERT" in s for s in sql_log)
        assert not any("journal_mode" in s for s in sql_log)

        # 3. Existing DB read + write (new conversationId): still ONE connection, prunes expired row on write
        connect_calls = 0
        sql_log.clear()
        out3 = mod._handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-sqlite-2",
                "invocationNum": 0,
                "lastUserInput": "Check Apollo 11 orbital booster",
            }
        )
        assert "apollo.md" in out3["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert connect_calls == 1
        assert any("DELETE FROM seen_injections" in s for s in sql_log)
        with contextlib.closing(orig_connect(str(plugin_data / "hook_state.db"))) as raw_conn:
            remaining = raw_conn.execute(
                "SELECT chunk_id FROM seen_injections WHERE conv_id = 'conv-expired'"
            ).fetchall()
            assert remaining == []
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_oci_dockerfile_and_compose_contracts() -> None:
    dockerfile_path = PROJECT_ROOT / "Dockerfile"
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert dockerfile_path.is_file()
    assert compose_path.is_file()

    df_text = dockerfile_path.read_text(encoding="utf-8")
    assert _HYGIENE_RE.search(df_text) is None
    assert df_text.count("FROM ") >= 2
    assert re.search(r"python:3\.(?:12|13)", df_text)
    assert "13306" in df_text
    assert "/healthz" in df_text
    assert "HEALTHCHECK" in df_text
    assert re.search(r"^USER\s+(?!root\b)\S+", df_text, re.MULTILINE)
    assert "yaw" in df_text and "daemon" in df_text and "run" in df_text

    compose_text = compose_path.read_text(encoding="utf-8")
    assert _HYGIENE_RE.search(compose_text) is None
    compose = yaml.safe_load(compose_text)
    services = compose["services"]
    assert "yaw" in services
    yaw_svc = services["yaw"]
    assert "host.docker.internal:host-gateway" in (yaw_svc.get("extra_hosts") or [])
    env_items = yaw_svc["environment"]
    env_str = "\n".join(env_items) if isinstance(env_items, list) else json.dumps(env_items)
    assert "YAW_HTTP_HOST=0.0.0.0" in env_str
    assert "YAW_AUTH_TOKEN=${YAW_AUTH_TOKEN:?" in env_str
    assert "YAW_BASE_URL=${YAW_BASE_URL:-http://host.docker.internal:8888/v1}" in env_str
    assert isinstance(env_items, list)
    assert "YAW_EMBEDDING_MODEL" in env_items
    assert "YAW_QA_MODEL" in env_items
    assert "--profile local-inference" in compose_text
    assert "http://inference:11434/v1" in compose_text
    assert "yaw:13306" in env_str and "localhost:13306" in env_str
    volumes_str = "\n".join(str(v) for v in yaw_svc["volumes"])
    assert ".yaw" in volumes_str
    assert "corpus" in volumes_str
    hc_test = " ".join(str(x) for x in yaw_svc["healthcheck"]["test"])
    assert "/healthz" in hc_test

    sidecars = [
        svc
        for name, svc in services.items()
        if name != "yaw" and isinstance(svc, dict) and "local-inference" in (svc.get("profiles") or [])
    ]
    assert len(sidecars) == 1


def test_yaw_hooks_run_cli_and_claude_cursor_harnesses_e2e(
    tmp_path: Path, _live_hook_mcp_server: tuple[str, Path, Path]
) -> None:
    empty_repo = tmp_path / "external_repo_without_yaw_toml"
    empty_repo.mkdir()
    plugin_data = tmp_path / "plugin_data"
    transcript = tmp_path / "harness_transcript.jsonl"
    transcript.write_text(
        json.dumps({"role": "user", "content": "Summarize Apollo 11 orbital booster telemetry"}) + "\n",
        encoding="utf-8",
    )

    mcp_url, _, server_raw_root = _live_hook_mcp_server
    env_live = {"YAW_MCP_URL": mcp_url, "PLUGIN_DATA": str(plugin_data)}

    # Prompt-only transcript (no substantive assistant response) writes zero notes
    assert _run_hook_in_proc(
        {
            "hook_event_name": "stop",
            "conversation_id": "cursor-prompt-only",
            "transcript_path": str(transcript),
            "prompt": "fallback prompt",
        },
        env_extra=env_live,
    ) == {"decision": "allow"}
    assert not list((server_raw_root / "sessions").glob("cursor-prompt-only-*.md"))

    with transcript.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "role": "assistant",
                    "content": (
                        "Summarized Apollo 11 orbital booster telemetry: nominal 42 bar calibration pressure "
                        "and clean stage separation verified."
                    ),
                }
            )
            + "\n"
        )

    # Portable `yaw hooks run` works from any repo without yaw.toml
    start_out = _run_cli_hook_subprocess(
        {"hookEventName": "SessionStart", "conversationId": "cli-conv-1"},
        cwd=empty_repo,
        env_extra=env_live,
    )
    assert "YAW Librarian daemon is ready" in start_out["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Claude Code payload (`UserPromptSubmit`, `prompt`, `session_id`)
    claude_pre = _run_cli_hook_subprocess(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "claude-sess-1",
            "prompt": "Check Apollo 11 orbital booster calibration valve",
        },
        cwd=empty_repo,
        env_extra=env_live,
    )
    claude_msg = claude_pre["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "apollo.md" in claude_msg
    assert (
        _run_hook_in_proc(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "claude-sess-1",
                "prompt": "Check Apollo 11 orbital booster calibration valve",
            },
            env_extra=env_live,
        )
        == {}
    )

    # Cursor payloads (`sessionStart`, `beforeSubmitPrompt`, `stop`, `conversation_id`, `prompt`, `transcript_path`)
    cursor_start = _run_hook_in_proc(
        {"hook_event_name": "sessionStart", "conversation_id": "cursor-conv-1"},
        env_extra=env_live,
    )
    assert "YAW Librarian daemon is ready" in cursor_start["injectSteps"][0]["systemMessage"]["systemMessage"]

    cursor_pre = _run_hook_in_proc(
        {
            "hook_event_name": "beforeSubmitPrompt",
            "conversation_id": "cursor-conv-1",
            "prompt": "Quantum Cryo Valve superfluid helium temperature",
            "transcript_path": str(transcript),
        },
        env_extra=env_live,
    )
    assert "cryo.md" in cursor_pre["injectSteps"][0]["systemMessage"]["systemMessage"]

    cursor_stop = _run_hook_in_proc(
        {
            "hook_event_name": "stop",
            "conversation_id": "cursor-conv-1",
            "transcript_path": str(transcript),
            "prompt": "fallback prompt",
        },
        env_extra=env_live,
    )
    assert cursor_stop == {"decision": "allow"}
    cursor_notes = list((server_raw_root / "sessions").glob("cursor-conv-1-*.md"))
    assert len(cursor_notes) == 1
    assert "Summarize Apollo 11 orbital booster telemetry" in cursor_notes[0].read_text(encoding="utf-8")

    # Offline fail-open preserves allow on lowercase stop
    closed_port = free_port()
    env_offline = {"YAW_MCP_URL": f"http://127.0.0.1:{closed_port}/mcp", "PLUGIN_DATA": str(plugin_data)}
    assert _run_hook_in_proc(
        {"hook_event_name": "stop", "conversation_id": "cursor-offline", "prompt": "offline prompt"},
        env_extra=env_offline,
    ) == {"decision": "allow"}


def test_yaw_hooks_run_config_url_path_and_bearer_auth(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    for var in ("YAW_MCP_URL", "YAW_HTTP_HOST", "YAW_HTTP_PORT", "YAW_HTTP_PATH", "YAW_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    custom_toml = tmp_path / "custom_yaw.toml"
    custom_toml.write_text(
        '[runtime]\nhttp_host = "0.0.0.0"\nhttp_port = 18888\nhttp_path = "custom-mcp"\nauth_token = "toml-tok-99"\n',
        encoding="utf-8",
    )
    assert mod._resolve_mcp_url(config_path=custom_toml) == "http://127.0.0.1:18888/custom-mcp"
    assert mod._resolve_auth_token(custom_toml) == "toml-tok-99"

    # YAW_HTTP_PATH / YAW_HTTP_HOST / YAW_HTTP_PORT / YAW_AUTH_TOKEN override yaw.toml
    monkeypatch.setenv("YAW_HTTP_HOST", "::")
    monkeypatch.setenv("YAW_HTTP_PATH", "env/mcp")
    monkeypatch.setenv("YAW_AUTH_TOKEN", "env-tok-77")
    assert mod._resolve_mcp_url(config_path=custom_toml) == "http://[::1]:18888/env/mcp"
    assert mod._resolve_auth_token(custom_toml) == "env-tok-77"
    monkeypatch.delenv("YAW_HTTP_HOST")
    monkeypatch.delenv("YAW_HTTP_PATH")
    monkeypatch.delenv("YAW_AUTH_TOKEN")

    # End-to-end `yaw hooks run --config <custom.toml>` against bearer-authenticated custom path HTTP server
    seen_paths: list[str] = []
    seen_auths: list[str | None] = []

    class _CustomAuthMcpHandler(http.server.BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            seen_paths.append(self.path)
            seen_auths.append(self.headers.get("Authorization"))
            if self.headers.get("Authorization") != "Bearer custom-hook-secret":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or "0")
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            req_id = req.get("id")
            if method == "initialize":
                res: dict[str, Any] = {"protocolVersion": "2025-03-26", "capabilities": {}}
            elif method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Mcp-Session-Id", "sess-custom")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            elif method == "resources/read":
                res = {
                    "contents": [
                        {
                            "uri": "yaw://status",
                            "text": json.dumps({"lifecycle": "ready", "num_chunks": 5, "wiki_cards": 1, "raw_docs": 0}),
                        }
                    ]
                }
            else:
                res = {"isError": False, "structuredContent": {"log_bf": 1.5, "results": []}}
            body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "sess-custom")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self) -> None:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CustomAuthMcpHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cli_toml = tmp_path / "cli_custom.toml"
        cli_toml.write_text(
            f'[runtime]\nhttp_host = "0.0.0.0"\nhttp_port = {srv.server_address[1]}\n'
            'http_path = "/custom-hook-mcp"\nauth_token = "custom-hook-secret"\n',
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "yaw", "--config", str(cli_toml), "hooks", "run"],
            input=json.dumps({"hookEventName": "SessionStart", "conversationId": "cfg-1"}).encode("utf-8"),
            capture_output=True,
            cwd=str(tmp_path),
            timeout=15,
            check=True,
        )
        out = json.loads(proc.stdout.decode("utf-8"))
        assert (
            "YAW Librarian daemon is ready (5 chunks indexed" in out["injectSteps"][0]["systemMessage"]["systemMessage"]
        )
        assert all(p == "/custom-hook-mcp" for p in seen_paths)
        assert all(a == "Bearer custom-hook-secret" for a in seen_auths)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5.0)


def test_plugin_mcp_config_precedence_with_yaw_toml_and_env(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    for var in ("YAW_MCP_URL", "YAW_HTTP_HOST", "YAW_HTTP_PORT", "YAW_HTTP_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)

    # Without yaw.toml or env overrides, real plugin mcp_config.json provides default endpoint.
    assert mod._resolve_mcp_url(MCP_CONFIG_PATH) == "http://127.0.0.1:13306/mcp"

    # Workspace yaw.toml overrides plugin mcp_config.json.
    (tmp_path / "yaw.toml").write_text('[runtime]\nhttp_port = 17777\nhttp_path = "/toml-mcp"\n', encoding="utf-8")
    assert mod._resolve_mcp_url(MCP_CONFIG_PATH) == "http://127.0.0.1:17777/toml-mcp"

    # YAW_HTTP_* env vars override both yaw.toml and plugin mcp_config.json.
    monkeypatch.setenv("YAW_HTTP_PORT", "19999")
    assert mod._resolve_mcp_url(MCP_CONFIG_PATH) == "http://127.0.0.1:19999/toml-mcp"

    monkeypatch.setenv("YAW_MCP_URL", "http://127.0.0.1:21111/direct")
    assert mod._resolve_mcp_url(MCP_CONFIG_PATH) == "http://127.0.0.1:21111/direct"


def test_pre_invocation_graph_footer_gaps_and_headroom(
    tmp_path: Path, _live_hook_mcp_server: tuple[str, Path, Path]
) -> None:
    mod = _load_hook_module()
    assert mod._PREINVOCATION_TOP_K == 4
    assert mod._MAX_PREINVOCATION_CHUNK_CHARS == 1600
    assert mod._MAX_PREINVOCATION_CHARS == 6000
    assert mod._PREINVOCATION_MAX_NEXT == 3
    assert mod._PREINVOCATION_MAX_LINKS == 8

    # 1. Clean header, query_gaps, filtered next (max 3), labeled links (max 8), and footer budget reservation
    big_chunk_1 = "Apollo calibration line. " * 230  # ~5750 chars: would crowd out footer unless reserved
    chunk_2 = "Second chunk dropped when chunk 1 + footer already fills budget."
    sample_fresh = [
        {
            "chunk_id": 11,
            "score": 0.91,
            "source": {"rel_posix_path": "apollo.md", "start_line": 1, "end_line": 4},
            "text": big_chunk_1,
        },
        {
            "chunk_id": 12,
            "score": 0.72,
            "source": {"rel_posix_path": "extra.md", "start_line": 1, "end_line": 3},
            "text": chunk_2,
        },
    ]
    sc_full = {
        "log_bf": 3.2,
        "query_gaps": {"in_corpus_not_shown": ["zircaloy"], "not_in_corpus": ["quasarzx"]},
        "next": [
            {"chunk_id": 11, "score": 0.9, "label": "Already Injected"},
            {"chunk_id": 21, "score": 0.8, "label": "Booster Spec"},
            {"chunk_id": 22, "score": 0.7, "label": "Cryo Valve"},
            {"chunk_id": 23, "score": 0.6, "label": "Guidance Bus"},
            {"chunk_id": 24, "score": 0.5, "label": "Overflow Fourth"},
        ],
        "links": [
            {"kind": "cite", "src": 11, "dst": 21, "src_label": "Apollo", "dst_label": "Booster Spec"},
            *(
                {
                    "kind": "pmi",
                    "src": 11,
                    "dst": 30 + k,
                    "term": f"rare{k}",
                    "src_label": "Apollo",
                    "dst_label": f"Doc {k}",
                }
                for k in range(9)
            ),
        ],
    }
    msg, ids, _ = mod._format_pre_invocation_payload(sample_fresh, structured_content=sc_full)
    assert ids == [11]
    assert len(msg) <= 6000
    assert msg.startswith("YAW relevant corpus context (verify disk paths/lines before citing):")
    assert "log_bf=" not in msg and "Pursuit telemetry:" not in msg
    assert "gaps: in corpus (not shown): zircaloy | not in corpus: quasarzx" in msg
    expected_next = (
        "Related unfetched chunks (use read_chunk/expand_neighbors): "
        '21 "Booster Spec", 22 "Cryo Valve", 23 "Guidance Bus"'
    )
    assert expected_next in msg
    assert "Already Injected" not in msg and "Overflow Fourth" not in msg
    assert 'Graph links (citations & shared rare terms): 11 "Apollo" -> 21 "Booster Spec"' in msg
    assert '~pmi("rare6")~' in msg and '~pmi("rare7")~' not in msg

    # 2. Live PreInvocation over MCP returns readable corpus context without log_bf / Pursuit telemetry
    mcp_url, _, _ = _live_hook_mcp_server
    out = _run_hook_in_proc(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "graph-live-1",
            "invocationNum": 0,
            "lastUserInput": "Quantum Cryo Valve superfluid helium operating temperature",
        },
        env_extra={"YAW_MCP_URL": mcp_url, "PLUGIN_DATA": str(tmp_path / "plugin_data")},
    )
    live_msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "cryo.md" in live_msg
    assert "log_bf=" not in live_msg and "Pursuit telemetry:" not in live_msg
    assert (
        mod._extract_invocation_query({"invocationNum": 0, "lastUserInput": "Check @[Quote] session_hook parity"})
        == "Check session_hook parity"
    )
    assert len(live_msg) <= 6000


def test_stop_hook_step_typed_and_role_schemas_gates_and_subagents(tmp_path: Path, monkeypatch: Any) -> None:
    mod = _load_hook_module()
    written_calls: list[dict[str, Any]] = []

    def _cap_write(_url: str, _method: str, params: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        _ = timeout
        written_calls.append(params["arguments"])
        return {}

    monkeypatch.setattr(mod, "_mcp_call", _cap_write)

    # 1. Step-typed JSONL: wrappers/@[Quote] + tool-only PLANNER_RESPONSE(content: None) + final PLANNER_RESPONSE
    step_transcript = tmp_path / "step_typed.jsonl"
    step_entries = [
        {
            "type": "USER_INPUT",
            "content": (
                "<CONTEXT_SUMMARY>Old summary should be dropped.</CONTEXT_SUMMARY>\n"
                "<USER_REQUEST>\nFix Stop hook @[Quote] parsing for api_key=sk-secret-1234567890\n</USER_REQUEST>\n"
                "<ADDITIONAL_METADATA>Host metadata dropped</ADDITIONAL_METADATA>"
            ),
        },
        {"type": "PLANNER_RESPONSE", "content": None, "tool_calls": [{"name": "read_file"}]},
        {
            "type": "PLANNER_RESPONSE",
            "content": (
                "Updated _extract_completed_turn in session_hook.py to support step-typed USER_INPUT "
                "and PLANNER_RESPONSE entries cleanly while gating outcomes under 80 characters."
            ),
        },
    ]
    step_transcript.write_text("\n".join(json.dumps(e) for e in step_entries) + "\n", encoding="utf-8")
    assert mod._handle_stop(
        {"hookEventName": "Stop", "conversationId": "ag-conv-1", "transcriptPath": str(step_transcript)}
    ) == {"decision": "allow"}
    assert len(written_calls) == 1
    ag_args = written_calls[0]
    assert ag_args["title"].startswith("Session: Fix Stop hook parsing for api_key=[REDACTED]")
    expected_ag_body = (
        "## Request\n\nFix Stop hook parsing for api_key=[REDACTED]\n\n## Outcome\n\nUpdated _extract_completed_turn"
    )
    assert expected_ag_body in ag_args["body"]
    for leaked in ("<CONTEXT_SUMMARY>", "<USER_REQUEST>", "<ADDITIONAL_METADATA>", "@[Quote]", "sk-secret-1234567890"):
        assert leaked not in ag_args["body"] and leaked not in ag_args["title"]

    # 2. Role-based OpenAI/Claude JSONL with list[{"type": "text", "text": ...}] content
    role_transcript = tmp_path / "role.jsonl"
    role_entries = [
        {"role": "user", "content": [{"type": "text", "text": "Explain RaBitQ IVF snapshot fallback."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Filtered queries falling below IVF_MIN_CHUNKS fall back cleanly to exact eligible-subset "
                        "1-bit byte-LUT cosine scoring."
                    ),
                }
            ],
        },
    ]
    role_transcript.write_text("\n".join(json.dumps(e) for e in role_entries) + "\n", encoding="utf-8")
    assert mod._handle_stop(
        {"hookEventName": "Stop", "conversationId": "role-conv-1", "transcriptPath": str(role_transcript)}
    ) == {"decision": "allow"}
    assert len(written_calls) == 2
    assert written_calls[1]["title"] == "Session: Explain RaBitQ IVF snapshot fallback."
    assert "exact eligible-subset 1-bit byte-LUT" in written_calls[1]["body"]

    # 3. Prompt-only, request-less subagent transcripts, and short (< 80 char) outcomes are never persisted
    short_transcript = tmp_path / "short.jsonl"
    short_transcript.write_text(
        json.dumps({"type": "USER_INPUT", "content": "Quick question"})
        + "\n"
        + json.dumps({"type": "PLANNER_RESPONSE", "content": "Done, looks good."})
        + "\n",
        encoding="utf-8",
    )
    subagent_no_user_transcript = tmp_path / "subagent_no_user.jsonl"
    subagent_no_user_transcript.write_text(
        json.dumps(
            {
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM_SDK",
                "content": "Execute Steps 1 through 5 cleanly across yaw/ and tests/.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "content": (
                    "Running background verification suite across all modified retrieval, QA, runtime, "
                    "CLI, and wiki modules before reporting back."
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    for skipped_payload in (
        {"hookEventName": "Stop", "conversationId": "skip-prompt-only", "lastUserInput": "Unanswered prompt"},
        {"hookEventName": "Stop", "conversationId": "skip-short", "transcriptPath": str(short_transcript)},
        {
            "hookEventName": "Stop",
            "conversationId": "skip-subagent-no-user",
            "transcriptPath": str(subagent_no_user_transcript),
        },
        {
            "hookEventName": "Stop",
            "conversationId": "skip-sub1",
            "transcriptPath": str(step_transcript),
            "parentConversationId": "parent-1",
        },
        {
            "hookEventName": "Stop",
            "conversationId": "skip-sub2",
            "transcriptPath": str(step_transcript),
            "parent_conversation_id": "parent-2",
        },
        {
            "hookEventName": "Stop",
            "conversationId": "skip-sub3",
            "transcriptPath": str(step_transcript),
            "isSubagent": True,
        },
        {
            "hookEventName": "Stop",
            "conversationId": "skip-sub4",
            "transcriptPath": str(step_transcript),
            "is_subagent": True,
        },
    ):
        assert mod._handle_stop(skipped_payload) == {"decision": "allow"}
    assert len(written_calls) == 2


def test_hook_noise_filters_utf8_span_overlap_self_echo_and_chronological_stop(
    tmp_path: Path, monkeypatch: Any
) -> None:
    mod = _load_hook_module()
    monkeypatch.setenv("PLUGIN_DATA", str(tmp_path / "plugin_data"))

    # 1. Sub-threshold log_bf (< ln(2)) is suppressed even when score > 0
    monkeypatch.setattr(
        mod,
        "_mcp_call",
        lambda *_a, **_kw: {
            "structuredContent": {
                "log_bf": 0.25,
                "results": [
                    {
                        "chunk_id": 101,
                        "score": 0.88,
                        "text": "weak noise",
                        "source": {"rel_posix_path": "x.md", "start_line": 1, "end_line": 2},
                    }
                ],
            }
        },
    )
    assert (
        mod._handle_pre_invocation({"hookEventName": "PreInvocation", "lastUserInput": "Query over eight chars"}) == {}
    )

    # 2. Span-overlap dedup blocks overlapping rel_path line spans even with new chunk_id,
    #    and raw:sessions/ self-echo blocks active prompt while preserving older session notes
    monkeypatch.setattr(
        mod,
        "_mcp_call",
        lambda *_a, **_kw: {
            "structuredContent": {
                "log_bf": 2.1,
                "results": [
                    {
                        "chunk_id": 201,
                        "score": 0.90,
                        "text": "Older pre-compaction decision: use WAL snapshot tx",
                        "source": {"rel_posix_path": "raw:sessions/old.md", "start_line": 1, "end_line": 5},
                    },
                    {
                        "chunk_id": 202,
                        "score": 0.85,
                        "text": (
                            "## Request\n\nCheck current user prompt self echo detection\n\n## Outcome\n\nVerified."
                        ),
                        "source": {"rel_posix_path": "raw:sessions/conv-self.md", "start_line": 1, "end_line": 5},
                    },
                ],
            }
        },
    )
    first_out = mod._handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-span",
            "invocationNum": 0,
            "lastUserInput": "Check current user prompt self echo detection",
        }
    )
    first_msg = first_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "raw:sessions/old.md" in first_msg
    assert "raw:sessions/conv-self.md" not in first_msg

    # Same file + overlapping line span under a different chunk_id (re-indexed file) is deduplicated
    monkeypatch.setattr(
        mod,
        "_mcp_call",
        lambda *_a, **_kw: {
            "structuredContent": {
                "log_bf": 2.1,
                "results": [
                    {
                        "chunk_id": 999,
                        "score": 0.92,
                        "text": "Edited pre-compaction note",
                        "source": {"rel_posix_path": "raw:sessions/old.md", "start_line": 3, "end_line": 8},
                    }
                ],
            }
        },
    )
    assert (
        mod._handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-span",
                "invocationNum": 0,
                "lastUserInput": "Check current user prompt self echo detection again",
            }
        )
        == {}
    )

    # 3. Dropped 2nd chunk under _MAX_PREINVOCATION_CHARS is NOT marked seen in DB, and UTF-8 stdin decodes cleanly
    big_chunk_1 = "Alpha chunk body " * 360
    small_chunk_2 = "Second chunk omitted when first fills budget"
    fmt_msg, fmt_ids, fmt_spans = mod._format_pre_invocation_payload(
        [
            {
                "chunk_id": 301,
                "score": 0.9,
                "text": big_chunk_1,
                "source": {"rel_posix_path": "a.md", "start_line": 1, "end_line": 5},
            },
            {
                "chunk_id": 302,
                "score": 0.8,
                "text": small_chunk_2,
                "source": {"rel_posix_path": "b.md", "start_line": 1, "end_line": 5},
            },
        ],
        structured_content={"log_bf": 2.5},
    )
    assert len(fmt_msg) <= mod._MAX_PREINVOCATION_CHARS
    assert fmt_ids == [301] and fmt_spans == [("a.md", 1, 5)]

    utf8_payload = json.dumps(
        {
            "hookEventName": "PreInvocation",
            "invocationNum": 0,
            "lastUserInput": "Check UTF-8 punctuation \u2026 and apostrophe \u2019",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(mod.sys, "stdin", io.TextIOWrapper(io.BytesIO(utf8_payload), encoding="cp1252"))
    monkeypatch.setattr(mod.sys, "stdout", io.StringIO())
    captured_queries: list[str] = []

    def _cap_mcp(_url: str, _method: str, params: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        _ = timeout
        captured_queries.append(str(params.get("arguments", {}).get("query", "")))
        return {"structuredContent": {"log_bf": 0.1, "results": []}}

    monkeypatch.setattr(mod, "_mcp_call", _cap_mcp)
    assert mod.main() == 0
    assert captured_queries == ["Check UTF-8 punctuation \u2026 and apostrophe \u2019"]

    # 4. Chronological Stop slugs differ cleanly per distinct user prompt
    written_slugs: list[str] = []

    def _rec_stop(_url: str, _method: str, params: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        _ = timeout
        written_slugs.append(params["arguments"]["slug"])
        return {}

    monkeypatch.setattr(mod, "_mcp_call", _rec_stop)
    for prompt_txt, outcome_txt in (
        (
            "First prompt before compaction",
            "Completed first investigation across RaBitQ IVF snapshot fallback and verified all invariants.",
        ),
        (
            "Second prompt after compaction",
            "Completed second investigation across session_hook Stop parsing and verified gitignore protection.",
        ),
    ):
        mod._handle_stop(
            {
                "hookEventName": "Stop",
                "conversationId": "conv-chrono",
                "lastUserInput": prompt_txt,
                "lastAssistantMessage": outcome_txt,
            }
        )
    assert len(written_slugs) == 2 and len(set(written_slugs)) == 2
