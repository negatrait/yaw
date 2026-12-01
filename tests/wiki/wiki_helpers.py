"""Shared real-substrate helpers for yaw/wiki tests."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from http.server import ThreadingHTTPServer
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tests.wire_replay import start_wire_replay_server, topic_embed

SCOUT_TOPICS: tuple[tuple[str, ...], ...] = (
    ("obsidian", "telemetry", "beacon", "calibrated", "xenon", "pressure"),
    ("warehouse", "mineral", "manifest"),
    ("cryostat", "helium"),
    ("coil", "niobium", "kelvin"),
    ("warehouse", "ledger"),
    ("alpha", "hub"),
    ("beta", "relay"),
    ("gamma", "valve"),
    ("delta", "sensor"),
)


def topic_embed_32(texts: list[str]) -> NDArray[np.float32]:
    """Embed texts into deterministic 32-d topic vectors."""
    return topic_embed(texts, dim=32)


def scout_topic_embed(texts: list[str]) -> NDArray[np.float32]:
    """Embed texts into 32-d topic vectors aligned with shared scout snapshot topics."""
    return topic_embed(texts, dim=32, topics=SCOUT_TOPICS, weight=2.0, noise_scale=0.01)


@contextlib.contextmanager
def wire_server(**kwargs: Any) -> Generator[tuple[ThreadingHTTPServer, dict[str, Any]]]:
    """Run and cleanly shut down a loopback wire replay server."""
    srv, state = start_wire_replay_server(**kwargs)
    try:
        yield srv, state
    finally:
        srv.shutdown()
        srv.server_close()
