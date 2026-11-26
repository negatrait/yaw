"""Opt-in live wire-contract drift tests comparing live endpoints against recorded fixtures."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import pytest

from tests.wire_replay import load_wire_template, load_wire_text, schema_shape

pytestmark = pytest.mark.live

_NULLABLE_CHAT_MSG_KEYS = frozenset({"content", "reasoning_content", "tool_calls", "refusal", "audio"})
_NULLABLE_TOP_KEYS = frozenset({"system_fingerprint", "logprobs"})


def _live_config() -> tuple[str, str]:
    base_url = os.environ.get("YAW_LIVE_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
    api_key = os.environ.get("YAW_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        pytest.skip("Set YAW_API_KEY or OPENAI_API_KEY to run --live wire contract checks.")
    return base_url, api_key


def _live_request(
    root_url: str,
    path: str,
    *,
    api_key: str = "",
    body: Mapping[str, Any] | None = None,
    raw_body: str | None = None,
) -> tuple[int, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data: bytes | None = None
    if raw_body is not None:
        data = raw_body.encode("utf-8")
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{root_url.rstrip('/')}{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            raw_bytes = bytes(resp.read())
            return int(resp.status), raw_bytes.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_bytes = bytes(exc.read())
        return int(exc.code), err_bytes.decode("utf-8", errors="replace")


def _assert_shape_subset(expected: Any, actual: Any, *, path: str = "$") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {actual!r}"
        for key, exp_val in expected.items():
            if key in {"timings", "completion_tokens_details", "prompt_tokens_details"} and key not in actual:
                continue
            assert key in actual, f"{path}: missing key {key!r} in live shape"
            if key in _NULLABLE_CHAT_MSG_KEYS | _NULLABLE_TOP_KEYS and (exp_val == "null" or actual[key] == "null"):
                continue
            _assert_shape_subset(exp_val, actual[key], path=f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {actual!r}"
        if expected:
            assert actual, f"{path}: expected non-empty list"
            _assert_shape_subset(expected[0], actual[0], path=f"{path}[0]")
        return
    assert actual == expected, f"{path}: expected {expected!r}, got {actual!r}"


def test_live_embeddings_wire_contract() -> None:
    base_url, api_key = _live_config()
    for enc_fmt, fixture_name in (("float", "embeddings_float.json"), ("base64", "embeddings_base64.json")):
        status, raw = _live_request(
            base_url,
            "/embeddings",
            api_key=api_key,
            body={"model": "embeddinggemma-2", "input": ["hello"], "encoding_format": enc_fmt},
        )
        assert status == 200
        live_shape = schema_shape(json.loads(raw))
        expected_shape = schema_shape(load_wire_template(fixture_name))
        assert live_shape == expected_shape


def test_live_chat_tool_and_text_wire_contract() -> None:
    base_url, api_key = _live_config()
    tool_req = {
        "model": "gemma-4-e4b",
        "messages": [{"role": "user", "content": "Call search_passages for lunar rover."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_passages",
                    "description": "Search passages",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ],
        "tool_choice": "required",
        "max_tokens": 512,
    }
    s_tool, b_tool = _live_request(base_url, "/chat/completions", api_key=api_key, body=tool_req)
    assert s_tool == 200
    _assert_shape_subset(schema_shape(load_wire_template("chat_tool_call.json")), schema_shape(json.loads(b_tool)))

    text_req = {"model": "gemma-4-e4b", "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 32}
    s_text, b_text = _live_request(base_url, "/chat/completions", api_key=api_key, body=text_req)
    assert s_text == 200
    _assert_shape_subset(schema_shape(load_wire_template("chat_text_reply.json")), schema_shape(json.loads(b_text)))


def test_live_error_and_metrics_wire_contract() -> None:
    base_url, api_key = _live_config()
    root_url = base_url.removesuffix("/v1")

    s_401, b_401 = _live_request(base_url, "/models")
    assert s_401 == 401
    assert schema_shape(json.loads(b_401)) == schema_shape(load_wire_template("error_401.json"))

    s_err, b_err = _live_request(base_url, "/chat/completions", api_key=api_key, raw_body="{bad")
    assert s_err >= 400
    assert schema_shape(json.loads(b_err)) == schema_shape(load_wire_template("error_500.json"))

    s_m, b_m = _live_request(root_url, "/metrics", api_key=api_key)
    assert s_m == 200
    expected_metrics = load_wire_text("prometheus_metrics.txt")
    assert "# TYPE llamacpp:predicted_tokens_seconds gauge" in expected_metrics
    assert "# TYPE llamacpp:predicted_tokens_seconds gauge" in b_m
    tps_lines = [ln for ln in b_m.splitlines() if ln.startswith("llamacpp:predicted_tokens_seconds ")]
    assert len(tps_lines) == 1
    assert math.isfinite(float(tps_lines[0].split()[1]))
