"""Session-scoped pre-indexed corpus fixtures for `tests/qa/`."""

from __future__ import annotations

import asyncio

import pytest

from tests.qa.qa_helpers import make_cfg, open_qa_runtime, populate_qa_corpus
from yaw.core import YawConfig


@pytest.fixture(scope="session")
def qa_corpus_snapshot(tmp_path_factory: pytest.TempPathFactory) -> YawConfig:
    """Build and pre-index the standard QA corpus once per test worker session."""
    snap_dir = tmp_path_factory.mktemp("qa_corpus_snapshot")
    cfg = make_cfg(snap_dir)
    assert cfg.corpus_root is not None
    populate_qa_corpus(cfg.corpus_root)

    async def _build() -> None:
        async with open_qa_runtime(cfg, lm=None):
            pass

    asyncio.run(_build())
    return cfg


@pytest.fixture
def qa_readonly_cfg(qa_corpus_snapshot: YawConfig) -> YawConfig:
    """Read-only config backed by the session pre-indexed QA corpus snapshot."""
    return qa_corpus_snapshot
