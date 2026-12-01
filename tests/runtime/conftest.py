"""Session-scoped shared read-only real-substrate runtimes and hook corpora."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from typing import Any

import pytest

from tests.runtime.runtime_helpers import seed_corpus_dir
from tests.wire_replay import topic_embed
from yaw.runtime import YawRuntime, runtime_lifespan

APOLLO_DOCS: dict[str, str] = {
    "sharp.md": "# Apollo Lunar\nApollo lunar moon commander Armstrong record.\n",
    "valve.md": "# Valve Reserve\nEmergency calibration valve archive.\n",
    "cryo.md": "# Cryo\nCryo helium superfluid reserve buffer.\n",
    **{
        f"orb_{idx}.md": (
            f"# Orbital Stage {idx}\n"
            f"Orbital booster specification note {idx}. Secondary telemetry reading confirms stability {idx}.\n"
        )
        for idx in range(7)
    },
}

SINGLE_DOC: dict[str, str] = {"doc.md": "# Doc\nOrbital booster valve specification record.\n"}


@pytest.fixture(scope="session")
def _session_ro_apollo_runtime(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[tuple[asyncio.Runner, YawRuntime]]:
    cfg = seed_corpus_dir(tmp_path_factory.mktemp("apollo_ro_rt"), APOLLO_DOCS)
    runner = asyncio.Runner()

    async def _enter() -> tuple[Any, YawRuntime]:
        cm = runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None)
        rt = await cm.__aenter__()
        return cm, rt

    cm, rt = runner.run(_enter())
    try:
        yield runner, rt
    finally:
        runner.run(cm.__aexit__(None, None, None))
        runner.close()


@pytest.fixture
def ro_apollo_rt(
    _session_ro_apollo_runtime: tuple[asyncio.Runner, YawRuntime],
) -> Generator[tuple[asyncio.Runner, YawRuntime]]:
    """Shared read-only `live=False` `YawRuntime` over `APOLLO_DOCS` with per-test state reset."""
    runner, rt = _session_ro_apollo_runtime

    def _reset() -> None:
        with rt.state_lock:
            rt.scout_queue = None
            rt.scout_seen_queries.clear()
            rt.nav_seen_harvests.clear()
            rt.nav_recent_recalls.clear()
            rt.nav_harvested.clear()
            rt.scout_written_rels.clear()
            rt.scout_queue_reserved = 0
            rt.last_error = None
            rt.lifecycle = "ready"
        rt.stop_event.clear()

    _reset()
    try:
        yield runner, rt
    finally:
        _reset()
