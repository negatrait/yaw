"""Shared real-substrate helpers for yaw/qa integration tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import dspy
import pytest

from tests.wire_replay import make_test_config, start_wire_replay_server, topic_embed
from yaw.core import EmbedFn, QAResult, YawConfig, YawRuntimeError
from yaw.qa import ask_question as run_qa
from yaw.runtime import YawRuntime, runtime_lifespan


def make_cfg(root: Path, **overrides: Any) -> YawConfig:
    """Build a test `YawConfig` with QA defaults."""
    defaults: dict[str, Any] = {
        "chunk_size": 1500,
        "chunk_overlap": 0,
        "min_chunk_size": 20,
        "queue_maxsize": 32,
    }
    defaults.update(overrides)
    return make_test_config(root, **defaults)


def populate_qa_corpus(corpus_root: Path, *, single_doc: bool = False) -> None:
    """Populate a sample multi-document or single-document corpus for QA tests."""
    corpus_root.mkdir(parents=True, exist_ok=True)
    if single_doc:
        (corpus_root / "solo.md").write_text(
            "# Solo Note\nNeil Armstrong was the Apollo 11 lunar module commander.\n",
            encoding="utf-8",
        )
        return
    (corpus_root / "alpha.md").write_text(
        "# Apollo 11 Mission\nNeil Armstrong served as the Apollo 11 Lunar Module commander on the Moon.\n",
        encoding="utf-8",
    )
    para_a = " ".join(f"Sentence {i}: Neil Armstrong grew up in Ohio (WapakonetaArchiveAlpha)." for i in range(1, 21))
    para_b = "Neil Armstrong played the XylophoneZither during childhood in Ohio. " + " ".join(
        f"Music note {i} from childhood collection." for i in range(1, 28)
    )
    (corpus_root / "bridge.md").write_text(f"# Wapakoneta Musician\n{para_a}\n\n{para_b}\n", encoding="utf-8")
    multi_paras = [
        f"Section {k}: " + " ".join(f"Orbital booster calibration item {k}_{j}." for j in range(1, 30))
        for k in range(1, 8)
    ]
    (corpus_root / "multi.json").write_text(
        json.dumps({"title": "Booster Manual", "text": "\n\n".join(multi_paras)}),
        encoding="utf-8",
    )
    (corpus_root / "booster_backup.md").write_text(
        "# Booster Backup\n"
        "See Booster Manual. Orbital booster backup valve specification for emergency stage separation.\n",
        encoding="utf-8",
    )
    for bg_i in range(6):
        (corpus_root / f"geology_{bg_i}.md").write_text(
            f"# Geology Field Note {bg_i}\n"
            f"Basalt and limestone mineral sample {bg_i} cataloged at survey station {bg_i}.\n",
            encoding="utf-8",
        )


def make_loopback_lm(server: ThreadingHTTPServer) -> dspy.LM:
    """Create a loopback `dspy.LM` bound to a wire replay HTTP server."""
    return dspy.LM(
        model="openai/gemma-4-e4b",
        model_type="chat",
        api_base=f"http://127.0.0.1:{server.server_port}/v1",
        api_key="test",
        temperature=1.0,
        cache=False,
        num_retries=0,
    )


def xml_tool_reply(thought: str, calls: list[dict[str, Any]]) -> str:
    """Format a synthetic XML `<tool_calls>` assistant response."""
    return f"<next_thought>{thought}</next_thought>\n<tool_calls>{json.dumps({'tool_calls': calls})}</tool_calls>"


@contextlib.asynccontextmanager
async def open_qa_runtime(
    cfg: YawConfig,
    *,
    live: bool = False,
    embed_fn: EmbedFn | None = None,
    lm: dspy.LM | None = None,
) -> AsyncGenerator[YawRuntime]:
    """Open a ready `YawRuntime` lifespan with deterministic 64-d `topic_embed` by default."""
    fn = embed_fn or (lambda ts: topic_embed(ts, dim=64))
    async with runtime_lifespan(cfg, live=live, wait_for_ready=True, embed_fn=fn, lm=lm) as rt:
        yield rt


def run_on_worker[T](fn: Callable[[], T]) -> T:
    """Execute a synchronous callable on a dedicated worker thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn).result()


def ask_sync(
    agent: dspy.Module, question: str, *, rt: YawRuntime, lm: dspy.LM, lm_sem: threading.Semaphore, **kw: Any
) -> QAResult:
    """Run synchronous `ask_question` serialized behind `lm_sem`."""
    with lm_sem, dspy.context(lm=lm):
        return run_qa(question, rt=rt, agent=agent, **kw)


@contextlib.contextmanager
def wire_qa_server(chat_responder: Any, **kwargs: Any) -> Generator[tuple[dspy.LM, dict[str, Any]]]:
    """Start a wire-replay server with a loopback `dspy.LM` and shut it down on exit."""
    srv, state = start_wire_replay_server(chat_responder=chat_responder, **kwargs)
    try:
        yield make_loopback_lm(srv), state
    finally:
        srv.shutdown()
        srv.server_close()


async def assert_wire_qa_error(
    rt: YawRuntime,
    agent: dspy.Module,
    question: str,
    chat_responder: Any,
    expected_code: str,
    **ask_kw: Any,
) -> None:
    """Assert `ask_question` against `chat_responder` fails with `expected_code`."""
    with wire_qa_server(chat_responder) as (lm, _):
        with pytest.raises(YawRuntimeError) as exc_info:
            await asyncio.to_thread(ask_sync, agent, question, rt=rt, lm=lm, lm_sem=threading.Semaphore(1), **ask_kw)
        assert exc_info.value.code == expected_code
