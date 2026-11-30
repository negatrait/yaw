"""Shared loopback HTTP wire replay server and sanitized real-shape fixtures for tests."""

from __future__ import annotations

import argparse
import base64
import copy
import functools
import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawConfig

WIRE_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "wire_shapes"

DEFAULT_TOPICS: tuple[tuple[str, ...], ...] = (
    ("orbital", "booster", "valve", "specification", "stage", "emergency", "calibration"),
    ("apollo", "lunar", "moon", "armstrong", "commander"),
    ("xylophone", "zither", "ohio", "music", "musician", "childhood", "wapakoneta", "instrument"),
    ("glacier", "fjord", "bergen", "harbor", "nordic"),
    ("cobalt", "rover", "battery"),
    ("quartz", "arctic", "turbine", "telemetry"),
    ("obsidian", "synthesis", "bridge", "notes"),
    ("alpha", "lattice", "protocol"),
    ("gamma", "theorem", "harmonic"),
    ("nordkanal", "dienst", "muller", "mueller", "strasse", "café", "cafe"),
    ("geology", "basalt", "limestone", "survey"),
    ("longsection", "chronicle", "paragraph", "archive"),
    ("ada", "notes", "wrote"),
    ("turing", "cambridge", "worked"),
)

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_URL_HOST_RE = re.compile(r"https?://[^\s\"'<>]+")
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Us" + r"ers\\[^\\/\s\"']+", re.IGNORECASE)
_POSIX_HOME_PATH_RE = re.compile(r"/ho" + r"me/[^/\s\"']+")
_GAUGE_TPS_RE = re.compile(r"^(llamacpp:predicted_tokens_seconds\s+)([-+]?\d+(?:\.\d+)?)$", re.MULTILINE)
_GAUGE_PROC_RE = re.compile(r"^(llamacpp:requests_processing\s+)([-+]?\d+(?:\.\d+)?)$", re.MULTILINE)


def free_port() -> int:
    """Bind an ephemeral loopback TCP port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def topic_embed_vec(
    text: str,
    *,
    dim: int = 16,
    topics: Sequence[Sequence[str]] | None = None,
    weight: float = 3.0,
    noise_scale: float = 0.01,
) -> NDArray[np.float32]:
    """Generate a deterministic L2-normalized topic embedding vector for tests."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    active_topics = DEFAULT_TOPICS if topics is None else topics
    low = text.casefold()
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    repeats = (dim + len(digest) - 1) // len(digest)
    vec = (np.frombuffer(digest * repeats, dtype=np.uint8)[:dim].astype(np.float32) - 127.5) * noise_scale
    for t_idx, keywords in enumerate(active_topics):
        axis = t_idx % dim
        for kw in keywords:
            if kw in low:
                vec[axis] += weight
    norm = max(float(np.linalg.norm(vec)), 1e-12)
    return (vec / norm).astype(np.float32, copy=False)


def topic_embed(
    texts: Sequence[str],
    *,
    dim: int = 16,
    topics: Sequence[Sequence[str]] | None = None,
    weight: float = 3.0,
    noise_scale: float = 0.01,
) -> NDArray[np.float32]:
    """Batch-generate deterministic L2-normalized topic embeddings for tests."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    rows = [topic_embed_vec(t, dim=dim, topics=topics, weight=weight, noise_scale=noise_scale) for t in texts]
    return np.vstack(rows).astype(np.float32, copy=False)


def make_test_config(root: Path, **overrides: Any) -> YawConfig:
    """Create a standard isolated YawConfig rooted at ``root`` with optional field overrides."""
    defaults: dict[str, Any] = {
        "workspace_root": root,
        "corpus_root": root / "corpus",
        "db_path": root / ".yaw" / "yaw.db",
        "lock_path": root / ".yaw" / "yaw.db.lock",
        "state_dir": root / ".yaw" / "coco_lmdb",
        "log_path": root / ".yaw" / "yaw.log",
        "status_path": root / ".yaw" / "status.json",
        "compiled_program_path": root / ".yaw" / "compiled_program.json",
        "api_key": "test",
        "http_port": free_port(),
    }
    defaults.update(overrides)
    return YawConfig(**defaults)


def tool_reply(thought: str, calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build an OpenAI assistant message containing native tool_calls."""
    return {
        "role": "assistant",
        "content": None,
        "reasoning_content": thought,
        "tool_calls": [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
            }
            for i, call in enumerate(calls)
        ],
    }


@functools.lru_cache(maxsize=16)
def _load_cached_json(name: str) -> dict[str, Any]:
    path = WIRE_FIXTURES_DIR / name
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Wire template {path} must be a JSON object.")
    return data


@functools.lru_cache(maxsize=16)
def _load_cached_text(name: str) -> str:
    return (WIRE_FIXTURES_DIR / name).read_text(encoding="utf-8")


def load_wire_template(name: str) -> dict[str, Any]:
    """Load a cloned JSON wire template from ``tests/fixtures/wire_shapes``."""
    return copy.deepcopy(_load_cached_json(name))


def load_wire_text(name: str) -> str:
    """Load a text wire fixture from ``tests/fixtures/wire_shapes``."""
    return _load_cached_text(name)


def render_embeddings_response(
    texts: Sequence[str],
    *,
    model: str = "embeddinggemma-2",
    dim: int = 16,
    encoding_format: str = "float",
    embed_vec_fn: Callable[[str], Sequence[float] | NDArray[np.floating[Any]]] | None = None,
) -> dict[str, Any]:
    """Clone a recorded ``/v1/embeddings`` envelope and inject deterministic test vectors."""
    template_name = "embeddings_base64.json" if encoding_format == "base64" else "embeddings_float.json"
    out = load_wire_template(template_name)
    out["model"] = model
    raw_template = out["data"][0] if out.get("data") else {"object": "embedding", "index": 0}
    item_template: dict[str, Any] = dict(raw_template) if isinstance(raw_template, Mapping) else {"object": "embedding"}
    items: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        raw_vec = embed_vec_fn(text) if embed_vec_fn is not None else topic_embed_vec(text, dim=dim)
        arr = np.asarray(raw_vec, dtype="<f4")
        encoded: str | list[float] = (
            base64.b64encode(arr.tobytes()).decode("ascii") if encoding_format == "base64" else [float(x) for x in arr]
        )
        item: dict[str, Any] = copy.deepcopy(item_template)
        item["object"] = "embedding"
        item["index"] = idx
        item["embedding"] = encoded
        items.append(item)
    out["data"] = items
    usage = out.get("usage")
    if isinstance(usage, dict):
        token_count = max(1, len(texts)) if texts else 0
        usage["prompt_tokens"] = token_count
        usage["total_tokens"] = token_count
    return out


def render_chat_response(
    content: str | Mapping[str, Any],
    *,
    model: str = "gemma-4-e4b",
    turn_idx: int = 0,
) -> dict[str, Any]:
    """Clone a recorded ``/v1/chat/completions`` envelope and inject a reply or tool call."""
    is_tool_dict = isinstance(content, Mapping)
    out = load_wire_template("chat_tool_call.json" if is_tool_dict else "chat_text_reply.json")
    out["id"] = f"chatcmpl-{turn_idx}"
    out["model"] = model
    choice = copy.deepcopy(out["choices"][0])
    choice["index"] = 0
    msg = dict(choice.get("message") or {})
    if is_tool_dict:
        msg["role"] = str(content.get("role", "assistant"))
        msg["content"] = content.get("content")
        msg["reasoning_content"] = content.get("reasoning_content")
        msg["tool_calls"] = copy.deepcopy(content.get("tool_calls"))
        choice["finish_reason"] = "tool_calls" if msg.get("tool_calls") else "stop"
    else:
        msg["role"] = "assistant"
        msg["content"] = str(content)
        if "reasoning_content" in msg:
            msg["reasoning_content"] = None
        if "tool_calls" in msg:
            msg["tool_calls"] = None
        choice["finish_reason"] = "stop"
    choice["message"] = msg
    out["choices"] = [choice]
    return out


def render_error_response(status_code: int, message: str) -> dict[str, Any]:
    """Clone a recorded OpenAI error envelope with the requested message."""
    out = load_wire_template("error_401.json" if status_code == 401 else "error_500.json")
    err = dict(out.get("error") or {})
    err["message"] = message
    if status_code == 401:
        err["type"] = "authentication_error"
    elif status_code >= 500:
        err["type"] = "api_error"
    else:
        err["type"] = "invalid_request_error"
    out["error"] = err
    return out


def render_prometheus_metrics(tps: float = 151.37, *, requests_processing: int = 1) -> str:
    """Clone recorded Prometheus ``/metrics`` output with deterministic gauge values."""
    text = load_wire_text("prometheus_metrics.txt")
    text = _GAUGE_TPS_RE.sub(rf"\g<1>{tps:.3f}", text)
    return _GAUGE_PROC_RE.sub(rf"\g<1>{int(requests_processing)}", text)


def schema_shape(value: Any) -> Any:
    """Compute a recursive JSON structural shape descriptor using type tags and dict keys."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return [] if not value else [schema_shape(value[0])]
    if isinstance(value, Mapping):
        return {str(k): schema_shape(v) for k, v in value.items()}
    return type(value).__name__


def _send_bytes(handler: BaseHTTPRequestHandler, status: int, content_type: str, raw: bytes) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Mapping[str, Any]) -> None:
    _send_bytes(handler, status, "application/json", json.dumps(payload).encode("utf-8"))


def _check_auth(handler: BaseHTTPRequestHandler, expected_auth: str | None) -> bool:
    if expected_auth is None:
        return True
    auth = handler.headers.get("Authorization")
    if auth == f"Bearer {expected_auth}":
        return True
    _send_json(handler, 401, render_error_response(401, "Not authenticated"))
    return False


def _read_validated_json_body(handler: BaseHTTPRequestHandler, *, validate_requests: bool) -> dict[str, Any] | None:
    content_type = handler.headers.get("Content-Type", "")
    if validate_requests and "application/json" not in content_type.lower():
        _send_json(handler, 400, render_error_response(400, "Content-Type must be application/json"))
        return None
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _send_json(handler, 400, render_error_response(400, "Invalid JSON in request body"))
        return None
    if not isinstance(payload, dict):
        _send_json(handler, 400, render_error_response(400, "Request body must be a JSON object"))
        return None
    return payload


def _validate_embeddings_payload(payload: Mapping[str, Any]) -> list[str] | str:
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        return "'model' must be a non-empty string."
    raw_in = payload.get("input")
    if isinstance(raw_in, str):
        texts = [raw_in]
    elif isinstance(raw_in, list) and raw_in and all(isinstance(x, str) for x in raw_in):
        texts = [str(x) for x in raw_in]
    else:
        return "'input' must be a string or non-empty list of strings."
    enc_fmt = payload.get("encoding_format", "float")
    if enc_fmt not in ("float", "base64"):
        return f"Unsupported encoding_format: {enc_fmt!r}"
    return texts


def _validate_chat_payload(payload: Mapping[str, Any]) -> str | None:
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        return "'model' must be a non-empty string."
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, Mapping) and "role" in m for m in msgs):
        return "'messages' must be a non-empty list of message objects."
    return None


def _handle_embeddings_post(
    handler: BaseHTTPRequestHandler,
    payload: Mapping[str, Any],
    state: dict[str, Any],
    lock: threading.Lock,
    cfg: Mapping[str, Any],
) -> None:
    validated = _validate_embeddings_payload(payload)
    if isinstance(validated, str):
        if cfg["validate_requests"]:
            _send_json(handler, 400, render_error_response(400, validated))
            return
        raw_in = payload.get("input", [])
        texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
    else:
        texts = validated

    with lock:
        state["embeddings"] += 1
        state["in_flight"] += 1
        state["peak"] = max(state["peak"], state["in_flight"])
        state["embed_inputs"].extend(texts)
    marker = cfg["hold_query_marker"]
    matches_marker = marker is None or any(marker in t for t in texts)
    try:
        if cfg["embed_delay_s"] > 0.0 and matches_marker:
            time.sleep(cfg["embed_delay_s"])
        if cfg["embed_gate"] is not None and matches_marker:
            cfg["embed_gate"].wait(timeout=15.0)
    finally:
        with lock:
            state["in_flight"] -= 1

    body = render_embeddings_response(
        texts,
        model=str(payload.get("model", "embeddinggemma-2")),
        dim=int(cfg["embed_dim"]),
        encoding_format=str(payload.get("encoding_format", "float")),
        embed_vec_fn=cfg["embed_vec_fn"],
    )
    _send_json(handler, 200, body)


def _handle_chat_post(
    handler: BaseHTTPRequestHandler,
    payload: dict[str, Any],
    state: dict[str, Any],
    lock: threading.Lock,
    cfg: Mapping[str, Any],
) -> None:
    if cfg["validate_requests"] and (err_msg := _validate_chat_payload(payload)) is not None:
        _send_json(handler, 400, render_error_response(400, err_msg))
        return
    with lock:
        turn_idx = int(state["chat"])
        state["chat"] += 1
        state["chat_in_flight"] += 1
        state["chat_peak"] = max(state["chat_peak"], state["chat_in_flight"])
        state["chat_requests"].append(payload)
    try:
        if cfg["chat_delay_s"] > 0.0:
            time.sleep(cfg["chat_delay_s"])
        responder = cfg["chat_responder"]
        if responder is None:
            _send_json(handler, 500, render_error_response(500, "unexpected chat call"))
            return
        status_code, content = responder(turn_idx, payload)
    finally:
        with lock:
            state["chat_in_flight"] -= 1

    if status_code != 200:
        _send_json(handler, status_code, render_error_response(status_code, str(content)))
        return
    out = render_chat_response(content, model=str(payload.get("model", "gemma-4-e4b")), turn_idx=turn_idx)
    _send_json(handler, 200, out)


def start_wire_replay_server(
    *,
    chat_responder: Callable[[int, dict[str, Any]], tuple[int, str | dict[str, Any]]] | None = None,
    embed_dim: int = 16,
    embed_vec_fn: Callable[[str], Sequence[float] | NDArray[np.floating[Any]]] | None = None,
    expected_auth: str | None = None,
    embed_gate: threading.Event | None = None,
    hold_query_marker: str | None = None,
    embed_delay_s: float = 0.0,
    chat_delay_s: float = 0.0,
    metrics_tps: float = 151.37,
    validate_requests: bool = True,
) -> tuple[ThreadingHTTPServer, dict[str, Any]]:
    """Start a threaded loopback HTTP server replaying recorded OpenAI/Prometheus wire templates."""
    state: dict[str, Any] = {
        "base_url": "",
        "embeddings": 0,
        "chat": 0,
        "metrics": 0,
        "in_flight": 0,
        "peak": 0,
        "chat_in_flight": 0,
        "chat_peak": 0,
        "embed_inputs": [],
        "chat_requests": [],
        "requests": [],
    }
    lock = threading.Lock()
    cfg: dict[str, Any] = {
        "chat_responder": chat_responder,
        "embed_dim": embed_dim,
        "embed_vec_fn": embed_vec_fn,
        "embed_gate": embed_gate,
        "hold_query_marker": hold_query_marker,
        "embed_delay_s": embed_delay_s,
        "chat_delay_s": chat_delay_s,
        "metrics_tps": metrics_tps,
        "validate_requests": validate_requests,
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization")
            with lock:
                state["requests"].append((self.path, auth, None))
            if not _check_auth(self, expected_auth):
                return
            if self.path == "/metrics":
                with lock:
                    state["metrics"] += 1
                raw = render_prometheus_metrics(float(cfg["metrics_tps"])).encode("utf-8")
                _send_bytes(self, 200, "text/plain; version=0.0.4; charset=utf-8", raw)
                return
            if self.path.endswith("/models"):
                _send_json(self, 200, {"object": "list", "data": []})
                return
            _send_json(self, 404, render_error_response(404, f"Unknown endpoint: {self.path}"))

        def do_POST(self) -> None:
            auth = self.headers.get("Authorization")
            if not _check_auth(self, expected_auth):
                with lock:
                    state["requests"].append((self.path, auth, None))
                return
            payload = _read_validated_json_body(self, validate_requests=bool(cfg["validate_requests"]))
            if payload is None:
                with lock:
                    state["requests"].append((self.path, auth, None))
                return
            with lock:
                state["requests"].append((self.path, auth, payload))
            if self.path.endswith("/embeddings"):
                _handle_embeddings_post(self, payload, state, lock, cfg)
                return
            if self.path.endswith("/chat/completions"):
                _handle_chat_post(self, payload, state, lock, cfg)
                return
            _send_json(self, 404, render_error_response(404, f"Unknown endpoint: {self.path}"))

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    state["base_url"] = f"http://127.0.0.1:{srv.server_port}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, state


def _sanitize_text(text: str, secret: str) -> str:
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _SK_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = _URL_HOST_RE.sub("http://127.0.0.1:8888", cleaned)
    cleaned = _WIN_USER_PATH_RE.sub(r"C:\\workspace", cleaned)
    return _POSIX_HOME_PATH_RE.sub("/workspace", cleaned)


def _sanitize_wire_json(obj: Any, *, model_name: str | None, secret: str) -> Any:
    if isinstance(obj, str):
        return _sanitize_text(obj, secret)
    if isinstance(obj, list):
        return [_sanitize_wire_json(x, model_name=model_name, secret=secret) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "model" and model_name is not None:
                out[k] = model_name
            elif k == "system_fingerprint" and isinstance(v, str):
                out[k] = "recorded-fp"
            else:
                out[k] = _sanitize_wire_json(v, model_name=model_name, secret=secret)
        return out
    return obj


def _probe_live(
    root_url: str,
    path: str,
    *,
    api_key: str,
    body: Mapping[str, Any] | None = None,
    raw_body: str | None = None,
    include_auth: bool = True,
) -> tuple[int, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if include_auth and api_key:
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


def record_wire_shapes(
    *,
    base_url: str = "http://127.0.0.1:8888/v1",
    api_key: str = "",
    out_dir: Path = WIRE_FIXTURES_DIR,
    embedding_model: str = "embeddinggemma-2",
    qa_model: str = "gemma-4-e4b",
) -> list[str]:
    """Capture and sanitize real wire-shape templates from a live OpenAI-compatible + Prometheus endpoint."""
    root_url = base_url.rstrip("/").removesuffix("/v1")
    v1_root = f"{root_url}/v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _save_json(filename: str, raw: str, *, model_name: str | None) -> None:
        parsed = json.loads(raw)
        cleaned = _sanitize_wire_json(parsed, model_name=model_name, secret=api_key)
        (out_dir / filename).write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
        written.append(filename)

    s_f, b_f = _probe_live(
        v1_root,
        "/embeddings",
        api_key=api_key,
        body={"model": embedding_model, "input": ["hello"], "encoding_format": "float"},
    )
    if s_f != 200:
        raise RuntimeError(f"Live /v1/embeddings float probe failed with status {s_f}")
    _save_json("embeddings_float.json", b_f, model_name=embedding_model)

    s_b, b_b = _probe_live(
        v1_root,
        "/embeddings",
        api_key=api_key,
        body={"model": embedding_model, "input": ["hello"], "encoding_format": "base64"},
    )
    if s_b == 200 and isinstance(json.loads(b_b)["data"][0]["embedding"], str):
        _save_json("embeddings_base64.json", b_b, model_name=embedding_model)
    else:
        fallback = json.loads((out_dir / "embeddings_float.json").read_text(encoding="utf-8"))
        arr = np.asarray(fallback["data"][0]["embedding"], dtype="<f4")
        fallback["data"][0]["embedding"] = base64.b64encode(arr.tobytes()).decode("ascii")
        (out_dir / "embeddings_base64.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        written.append("embeddings_base64.json")

    tool_req = {
        "model": qa_model,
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
    s_ct, b_ct = _probe_live(v1_root, "/chat/completions", api_key=api_key, body=tool_req)
    if s_ct != 200:
        raise RuntimeError(f"Live /v1/chat/completions tool probe failed with status {s_ct}")
    _save_json("chat_tool_call.json", b_ct, model_name=qa_model)

    text_req = {"model": qa_model, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 32}
    s_cx, b_cx = _probe_live(v1_root, "/chat/completions", api_key=api_key, body=text_req)
    if s_cx != 200:
        raise RuntimeError(f"Live /v1/chat/completions text probe failed with status {s_cx}")
    _save_json("chat_text_reply.json", b_cx, model_name=qa_model)

    s_401, b_401 = _probe_live(v1_root, "/models", api_key="", include_auth=False)
    if s_401 != 401:
        raise RuntimeError(f"Live /v1/models unauthenticated probe expected 401, got {s_401}")
    _save_json("error_401.json", b_401, model_name=None)

    s_err, b_err = _probe_live(v1_root, "/chat/completions", api_key=api_key, raw_body="{bad")
    if s_err < 400:
        raise RuntimeError(f"Live /v1/chat/completions empty-body probe expected 4xx/5xx, got {s_err}")
    err_obj = _sanitize_wire_json(json.loads(b_err), model_name=None, secret=api_key)
    err_obj["error"]["message"] = "Internal Server Error"
    err_obj["error"]["type"] = "api_error"
    err_obj["error"]["param"] = None
    (out_dir / "error_500.json").write_text(json.dumps(err_obj, indent=2) + "\n", encoding="utf-8")
    written.append("error_500.json")

    s_m, b_m = _probe_live(root_url, "/metrics", api_key=api_key)
    if s_m != 200:
        raise RuntimeError(f"Live /metrics probe failed with status {s_m}")
    (out_dir / "prometheus_metrics.txt").write_text(_sanitize_text(b_m, api_key), encoding="utf-8")
    written.append("prometheus_metrics.txt")

    return written


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record sanitized wire-shape templates from a live backend.")
    parser.add_argument("--record", action="store_true", help="Record wire templates into tests/fixtures/wire_shapes/")
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1", help="OpenAI-compatible base URL")
    args = parser.parse_args(argv)
    if not args.record:
        parser.print_help()
        return 0
    api_key = os.environ.get("YAW_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    written = record_wire_shapes(base_url=args.base_url, api_key=api_key)
    for name in written:
        print(f"Recorded {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
