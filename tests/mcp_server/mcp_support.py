"""Shared local helpers for split MCP server integration tests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from fastmcp import Client

from tests.wire_replay import make_test_config, topic_embed
from yaw.core import YawConfig
from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
from yaw.runtime import control_token_path, format_recall_text


def _assert_mcp_recall_tool_result(rec_res: Any, *, expected_text: str | None = None) -> dict[str, Any]:
    rec = rec_res.structured_content
    assert rec is not None and rec_res.data == rec
    assert len(rec_res.content) == 1
    rec_text = getattr(rec_res.content[0], "text", "")
    assert rec_text == format_recall_text(rec)
    if expected_text is not None:
        assert rec_text == expected_text
    assert "query" not in rec and "top_k" not in rec
    return rec


def _cfg(root: Path, **overrides: Any) -> YawConfig:
    defaults: dict[str, Any] = {"chunk_size": 140, "chunk_overlap": 20, "min_chunk_size": 20}
    defaults.update(overrides)
    return make_test_config(root, **defaults)


async def _read_text_resource(client: Client[Any], uri: str) -> str:
    items = await client.read_resource(uri)
    assert len(items) == 1
    return str(getattr(items[0], "text", ""))


async def _read_json_resource(client: Client[Any], uri: str) -> Any:
    return json.loads(await _read_text_resource(client, uri))


def _stop_via_control_token(cfg: YawConfig, *, base_host: str = "127.0.0.1") -> httpx.Response:
    tok_path = control_token_path(cfg)
    assert tok_path.is_file()
    token = tok_path.read_text(encoding="ascii").strip()
    return httpx.post(
        f"http://{base_host}:{cfg.http_port}/_internal/stop",
        headers={"X-Yaw-Control-Token": token},
        timeout=5.0,
    )


def _wait_http_ready(port: int, srv_errors: list[BaseException], *, host: str = "127.0.0.1") -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"http://{host}:{port}/readyz", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    pytest.fail(f"serve_http did not become ready; errors={srv_errors}")


def _build_apollo_snapshot(root: Path) -> Path:
    cfg = _cfg(root, wiki_root=root / "wiki", raw_root=root / "raw", qa_model="")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)
    (cfg.corpus_root / "notes.md").write_text(
        "# Corpus Notes\nCorpus notes track helium thruster baseline calibration.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "alpha.md").write_text(
        "# Apollo 11\nNeil Armstrong commanded Apollo 11 lunar descent.\n",
        encoding="utf-8",
    )
    session = start_pipeline(cfg, live=False, embed_fn=topic_embed)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)
    return root
