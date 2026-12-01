"""Shared helpers and canonical fixture specs for `tests/optimize/`."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

from tests.wire_replay import start_wire_replay_server
from yaw.datasets import DatasetBundle, prepare_dataset_bundle


@contextlib.contextmanager
def wire_opt_server(chat_responder: Any, **kwargs: Any) -> Generator[tuple[str, dict[str, Any]]]:
    """Start a loopback wire-replay server yielding `(base_url, state)` and shut it down cleanly."""
    srv, state = start_wire_replay_server(chat_responder=chat_responder, **kwargs)
    try:
        yield str(state["base_url"]), state
    finally:
        srv.shutdown()
        srv.server_close()


def make_sample_bundle(
    root: Path,
    dataset: str,
    corpus: list[dict[str, Any]],
    questions: list[dict[str, Any]],
) -> DatasetBundle:
    """Write `corpus` + `questions` JSON into `root` and prepare a dataset bundle."""
    root.mkdir(parents=True, exist_ok=True)
    cp, qp = root / f"{dataset}_corpus.json", root / f"{dataset}_questions.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    return prepare_dataset_bundle(dataset, cp, qp, root / "bundles")
