"""Shared helpers and fixtures for unmocked YawRuntime integration tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.wire_replay import make_test_config
from yaw.core import YawConfig, YawRuntimeError
from yaw.runtime import (
    YawRuntime,
    aexpand_neighbors_payload,
    aread_chunk_payload,
    read_wiki_entry,
    write_wiki_and_sync,
)


def _cfg(root: Path, **overrides: Any) -> YawConfig:
    defaults: dict[str, Any] = {"chunk_size": 140, "chunk_overlap": 20, "min_chunk_size": 20, "queue_maxsize": 32}
    defaults.update(overrides)
    return make_test_config(root, **defaults)


def seed_corpus_dir(
    root: Path,
    docs: Mapping[str, str],
    *,
    raw_notes: Mapping[str, tuple[str, str, str]] | None = None,
    wiki_root_enabled: bool = True,
    raw_root_enabled: bool = False,
    **cfg_overrides: Any,
) -> YawConfig:
    """Create a real corpus (and optional wiki/raw dirs + notes) under `root` and return its `YawConfig`."""
    from yaw.wiki import write_raw_note

    overrides = dict(cfg_overrides)
    if wiki_root_enabled and "wiki_root" not in overrides:
        overrides["wiki_root"] = root / "wiki"
    elif not wiki_root_enabled and "wiki_root" not in overrides:
        overrides["wiki_root"] = None
    if raw_root_enabled and "raw_root" not in overrides:
        overrides["raw_root"] = root / ".yaw" / "raw"
    cfg = _cfg(root, **overrides)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True, exist_ok=True)
    if cfg.wiki_root is not None:
        cfg.wiki_root.mkdir(parents=True, exist_ok=True)
    if cfg.raw_root is not None:
        cfg.raw_root.mkdir(parents=True, exist_ok=True)
    for rel, content in docs.items():
        target = cfg.corpus_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    if raw_notes is not None and cfg.raw_root is not None:
        for slug, (title, body, kind) in raw_notes.items():
            write_raw_note(cfg.raw_root, slug, title, body, kind=kind)
    return cfg


async def _assert_invalid_id_and_wiki_inputs(rt: YawRuntime) -> None:
    bad_ids: tuple[Any, ...] = (0, -1, True, False, "1", 1.5)
    for bad_id in bad_ids:
        with pytest.raises(YawRuntimeError) as exc_exp:
            await aexpand_neighbors_payload(rt, bad_id)
        assert exc_exp.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_read:
            await aread_chunk_payload(rt, bad_id)
        assert exc_read.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_wiki:
            await write_wiki_and_sync(
                rt,
                slug="bad-id",
                title="Bad",
                body=f"Text [chunk_id={bad_id}].",
                source_chunk_ids=[bad_id],
            )
        assert exc_wiki.value.code == "INVALID_INPUT"

    with pytest.raises(YawRuntimeError) as exc_entry:
        read_wiki_entry(rt, "../escape")
    assert exc_entry.value.code == "INVALID_INPUT"
