"""Unmocked integration tests for declarative CocoIndex 5-table SQLite, unicode61 FTS5, and SoA RaBitQ pipeline."""

from __future__ import annotations

import base64
import contextlib
import json
import sqlite3
import threading
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

from tests.wire_replay import (
    make_test_config,
    start_wire_replay_server,
    topic_embed,
)
from yaw.core import (
    YawConfig,
)
from yaw.retrieval import open_readonly_db


def _hash_embed(texts: list[str], *, dim: int = 16) -> NDArray[np.float32]:
    return topic_embed(texts, dim=dim)


def _make_cfg(
    root: Path,
    *,
    chunk_size: int = 300,
    chunk_overlap: int = 40,
    min_chunk_size: int = 20,
    embed_batch_size: int | None = None,
    embed_max_in_flight: int | None = None,
) -> YawConfig:
    overrides: dict[str, Any] = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chunk_size": min_chunk_size,
    }
    if embed_batch_size is not None:
        overrides["embed_batch_size"] = embed_batch_size
    if embed_max_in_flight is not None:
        overrides["embed_max_in_flight"] = embed_max_in_flight
    return make_test_config(root, **overrides)


def _open_ro(db_path: Path) -> contextlib.closing[sqlite3.Connection]:
    return contextlib.closing(open_readonly_db(db_path))


@contextlib.contextmanager
def _wire_server(**kwargs: Any) -> Generator[tuple[ThreadingHTTPServer, dict[str, Any]]]:
    srv, state = start_wire_replay_server(**kwargs)
    try:
        yield srv, state
    finally:
        srv.shutdown()
        srv.server_close()


@contextlib.contextmanager
def _loopback_embed_server_handler(handler_cls: type[BaseHTTPRequestHandler]) -> Generator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _make_http_cfg(root: Path, *, base_url: str, embedding_model: str, min_chunk_size: int = 10) -> YawConfig:
    return make_test_config(
        root,
        base_url=base_url,
        api_key="test-token",
        provider="openai",
        embedding_model=embedding_model,
        embedding_task_mode="distinct-titled",
        chunk_size=300,
        chunk_overlap=40,
        min_chunk_size=min_chunk_size,
    )


@contextlib.contextmanager
def _keepalive_embed_server() -> Generator[tuple[int, dict[str, Any]]]:
    lock = threading.Lock()
    stats: dict[str, Any] = {"tcp_conns": 0, "requests": []}

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        @override
        def setup(self) -> None:
            with lock:
                stats["tcp_conns"] += 1
            super().setup()

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            raw_in = payload["input"]
            texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
            with lock:
                stats["requests"].append(
                    {"model": payload.get("model"), "encoding_format": payload.get("encoding_format"), "texts": texts}
                )
            vecs = (_hash_embed(texts, dim=8) * 3.0).astype(np.float32)
            items = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": (
                        base64.b64encode(vecs[i].astype("<f4").tobytes()).decode("ascii")
                        if "b64" in texts[i]
                        else vecs[i].tolist()
                    ),
                }
                for i in reversed(range(len(texts)))
            ]
            body = json.dumps(
                {
                    "object": "list",
                    "data": items,
                    "model": str(payload.get("model", "")),
                    "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, stats
    finally:
        server.shutdown()
        server.server_close()
