"""Real-subprocess and live Streamable HTTP MCP tests for the .agents/plugins/yaw workspace plugin."""

from __future__ import annotations

import contextlib
import importlib.util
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
from typing import Any

import uvicorn
import yaml

from tests.wire_replay import free_port, make_test_config, topic_embed
from yaw.mcp_server import create_mcp_app
from yaw.runtime import runtime_lifespan

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
    spec = importlib.util.spec_from_file_location("yaw_session_hook", HOOK_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


@contextlib.contextmanager
def _start_live_mcp_server(tmp_path: Path) -> Generator[tuple[str, Path, Path]]:
    cfg = make_test_config(
        tmp_path,
        wiki_root=tmp_path / "server_wiki",
        raw_root=tmp_path / "server_raw",
        qa_model="",
        chunk_size=600,
        chunk_overlap=20,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)
    (cfg.corpus_root / "apollo.md").write_text(
        "# Apollo 11 Guidance\n"
        "Apollo 11 orbital booster calibration valve operates at 42 bar nominal.\n"
        "Neil Armstrong commanded the Apollo 11 lunar descent.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "booster.md").write_text(
        "# Booster Telemetry\nOrbital booster telemetry verifies stage separation pressure at 42 bar.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "cryo.md").write_text(
        "# Quantum Cryo Valve\nQuantum Cryo Valve maintains superfluid helium at 1.9 Kelvin.\n",
        encoding="utf-8",
    )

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


def test_workspace_plugin_manifest_mcp_hooks_skill_and_hygiene(tmp_path: Path) -> None:
    plugin_meta = json.loads(PLUGIN_JSON_PATH.read_text(encoding="utf-8"))
    assert plugin_meta == {"name": "yaw", "disabled": True}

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

    for path in (PLUGIN_JSON_PATH, MCP_CONFIG_PATH, HOOKS_JSON_PATH, HOOK_SCRIPT_PATH, SKILL_MD_PATH):
        text = path.read_text(encoding="utf-8")
        assert _HYGIENE_RE.search(text) is None, f"Rule 15 hygiene leak in {path}"

    mod = _load_hook_module()
    old_env = {k: os.environ.pop(k, None) for k in ("YAW_MCP_URL", "YAW_HTTP_HOST", "YAW_HTTP_PORT")}
    try:
        assert mod._resolve_mcp_url() == "http://127.0.0.1:13306/mcp"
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


def test_hooks_end_to_end_over_live_streamable_http_mcp_and_offline_fail_open(tmp_path: Path) -> None:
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
                json.dumps({"role": "assistant", "content": "Checked Apollo 11 orbital booster calibration"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    container_cwd = tmp_path / "container_ws"
    container_cwd.mkdir()
    plugin_data = tmp_path / "plugin_data"

    with _start_live_mcp_server(tmp_path / "srv") as (mcp_url, server_wiki_root, server_raw_root):
        env_live = {"YAW_MCP_URL": mcp_url, "PLUGIN_DATA": str(plugin_data)}

        # 1. SessionStart reads yaw://status over JSON-RPC MCP
        out_start = _run_hook_subprocess(
            {"hookEventName": "SessionStart", "conversationId": "conv-123"},
            env_extra=env_live,
        )
        start_msg = out_start["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "3 chunks indexed" in start_msg and "0 wiki cards" in start_msg and "0 raw docs" in start_msg
        assert "recall/expand_neighbors/read_chunk/write" in start_msg

        # 2. PreInvocation runs continuously (invocationNum >= 0), deduplicating seen chunk_ids in SQLite WAL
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
        assert "apollo.md" in pre_msg
        assert "sk-secret-99999999" not in pre_msg
        assert len(pre_msg) <= 2400
        db_path = plugin_data / "hook_state.db"
        assert db_path.is_file()

        # Repeating same query on invocationNum=0 or invocationNum=1 for same conversationId yields {} via SQLite dedup
        assert (
            _run_hook_subprocess(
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
        assert (
            _run_hook_subprocess(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "conv-dedup",
                    "invocationNum": 1,
                    "transcriptPath": str(transcript),
                    "lastUserInput": "Apollo 11 lunar descent",
                },
                env_extra=env_live,
            )
            == {}
        )

        # Updating assistant reasoning/thinking/tool intent in transcript triggers fresh unseen injection on turn > 0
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
        out_pre1 = _run_hook_subprocess(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-dedup",
                "invocationNum": 1,
                "transcriptPath": str(transcript),
                "lastUserInput": "Apollo 11 lunar descent",
            },
            env_extra=env_live,
        )
        pre1_msg = out_pre1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "cryo.md" in pre1_msg
        assert "apollo.md" not in pre1_msg

        # Same transcript turn repeated yields {} once cryo chunk is recorded
        assert (
            _run_hook_subprocess(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "conv-dedup",
                    "invocationNum": 2,
                    "transcriptPath": str(transcript),
                    "lastUserInput": "Apollo 11 lunar descent",
                },
                env_extra=env_live,
            )
            == {}
        )

        # Fresh conversationId receives Apollo chunks cleanly
        out_pre_omitted = _run_hook_subprocess(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-fresh",
                "lastUserInput": "Apollo 11 lunar descent",
            },
            env_extra=env_live,
        )
        assert "apollo.md" in out_pre_omitted["injectSteps"][0]["systemMessage"]["systemMessage"]

        assert (
            _run_hook_subprocess(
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
        assert not (server_wiki_root / "sessions" / "conv-abc-123.md").exists()
        note_path = server_raw_root / "sessions" / "conv-abc-123.md"
        assert note_path.is_file()
        note_text = note_path.read_text(encoding="utf-8")
        for leaked in ("sk-secret-1234567890", "custom-secret-123", "toml secret 456", "hunter2", "tok-xyz-999"):
            assert leaked not in note_text
        assert "[REDACTED]" in note_text
        assert "# Session Note: conv/abc-123" in note_text

        # Non-terminal or continuationActive stops do not write
        assert _run_hook_subprocess(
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

        assert _run_hook_subprocess(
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
        out_bad_db_pre = _run_hook_subprocess(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-unwritable",
                "invocationNum": 0,
                "lastUserInput": "Apollo 11 lunar descent",
            },
            env_extra=env_bad_db,
        )
        assert "apollo.md" in out_bad_db_pre["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert _run_hook_subprocess(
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
    assert _run_hook_subprocess({"hookEventName": "SessionStart"}, env_extra=env_offline) == {}
    assert (
        _run_hook_subprocess(
            {"hookEventName": "PreInvocation", "invocationNum": 0, "lastUserInput": "Apollo 11 lunar descent"},
            env_extra=env_offline,
        )
        == {}
    )
    assert _run_hook_subprocess(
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

    for bad_stdin in (b"{not valid json", b"\xff\xfe\xfd", b"null", b"[]"):
        proc = _run_raw_hook_subprocess(bad_stdin, env_extra=env_offline, check=True)
        assert json.loads(proc.stdout.decode("utf-8")) == {}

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
