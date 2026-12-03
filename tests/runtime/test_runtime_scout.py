"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dspy.utils.exceptions import DSPyError
from numpy.typing import NDArray

import yaw.runtime as yaw_runtime
import yaw.runtime.recall_ops as rt_recall
import yaw.runtime.scout as rt_scout
import yaw.runtime.state as rt_state
import yaw.runtime.wiki_heal as rt_wiki_heal
from tests.runtime.runtime_helpers import (
    _cfg,
)
from tests.wire_replay import DEFAULT_TOPICS, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawRuntimeError, make_raw_rel_path
from yaw.retrieval import (
    empty_retrieval_index,
    find_pmi_citation_blindspots,
    hydrate_chunk_ids,
    hydrate_passage,
)
from yaw.runtime import (
    YawRuntime,
    aexpand_neighbors_payload,
    aread_chunk_payload,
    arecall_payload,
    get_retrieval_index,
    get_ro_conn,
    list_wiki_entries,
    prepare_scout_context,
    runtime_lifespan,
    wait_for_scout_idle,
    write_wiki_and_sync,
)
from yaw.wiki import build_scout_predictor, create_lm, lint_wiki


def test_write_wiki_and_sync_reactive_event_persistence_and_stale_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    alpha_path = cfg.corpus_root / "alpha.md"
    alpha_path.write_text("# Apollo 11\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            apollo_hits = await arecall_payload(rt, "Apollo 11", top_k=2)
            alpha_cid = int(apollo_hits["results"][0]["chunk_id"])

            sleep_calls: list[float] = []

            async def _no_poll_sleep(delay: float) -> None:
                sleep_calls.append(delay)
                raise AssertionError(f"write_wiki_and_sync must await Event reactively, not sleep({delay})")

            with monkeypatch.context() as mp:
                mp.setattr(asyncio, "sleep", _no_poll_sleep)
                res = await write_wiki_and_sync(
                    rt,
                    slug="reactive-card",
                    title="Reactive Card",
                    body="Reactive wiki card indexed without polling.",
                    source_chunk_ids=[alpha_cid],
                    wait_for_sync=True,
                )
            assert sleep_calls == []
            assert res["changed"] is True and res["synced"] is True and res["card_queued"] is False
            assert "wiki:reactive-card.md" in get_retrieval_index(rt).doc_titles

            queued = await write_wiki_and_sync(
                rt,
                slug="async-card",
                title="Async Card",
                body="Queued card body.",
                wait_for_sync=False,
            )
            assert queued["changed"] is True and queued["synced"] is False and queued["card_queued"] is True

            alpha_path.write_text("# Apollo 11\nModified disk text after indexing.\n", encoding="utf-8")
            with pytest.raises(YawRuntimeError) as exc_stale:
                await write_wiki_and_sync(
                    rt,
                    slug="stale-src",
                    title="Stale Source",
                    body="Should reject stale disk file.",
                    source_chunk_ids=[alpha_cid],
                )
            assert exc_stale.value.code == "CONSISTENCY_ERROR"

    asyncio.run(_run())

    async def _verify_restart() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt_restart:
            assert "wiki:reactive-card.md" in get_retrieval_index(rt_restart).doc_titles

    asyncio.run(_verify_restart())


def test_background_scout_queue_with_and_without_slm(tmp_path: Path) -> None:
    chat_gate = threading.Event()

    def _scout_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chat_gate.wait(timeout=10.0)
        cids = list(
            dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", json.dumps(req.get("messages", []))))
        )
        assert len(cids) >= 2, "Expected >=2 [chunk_id=<int>] in scout prompt"
        fields = {
            "slug": "scout-bridge",
            "pref_label": "Scout Bridge",
            "scope": "Apollo lunar telemetry bridge.",
            "alt_labels": "booster bridge",
            "kind": "concept",
            "body": f"Grounded Apollo telemetry synthesis note [chunk_id={cids[0]}] [chunk_id={cids[1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_scout_chat)
    try:
        cfg_slm = replace(
            _cfg(tmp_path / "with_slm"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "with_slm" / "wiki",
        )
        assert cfg_slm.corpus_root is not None and cfg_slm.wiki_root is not None
        cfg_slm.corpus_root.mkdir(parents=True)
        cfg_slm.wiki_root.mkdir(parents=True)
        for idx in range(4):
            (cfg_slm.corpus_root / f"doc_{idx}.md").write_text(
                f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
                encoding="utf-8",
            )
        (cfg_slm.corpus_root / "doc_4.md").write_text(
            "# Glacier Survey\nNordic fjord basalt limestone geology archive.\n",
            encoding="utf-8",
        )
        (cfg_slm.corpus_root / "doc_5.md").write_text(
            "# Orchestra Notes\nXylophone zither childhood instrument study.\n",
            encoding="utf-8",
        )

        async def _run_slm() -> None:
            async with runtime_lifespan(
                cfg_slm, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg_slm)
            ) as rt:
                assert rt.scout_queue is not None
                t0 = time.monotonic()
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert time.monotonic() - t0 < 2.0
                assert payload["card_queued"] is True

                wait_evt = asyncio.Event()
                rt.reconcile_waiters.add(wait_evt)
                try:
                    chat_gate.set()
                    deadline = time.monotonic() + 15.0
                    while "wiki:scout-bridge.md" not in get_retrieval_index(rt).doc_titles:
                        remaining = deadline - time.monotonic()
                        assert remaining > 0, "Background scout card was not indexed in time"
                        wait_evt.clear()
                        await asyncio.wait_for(wait_evt.wait(), timeout=remaining)
                finally:
                    rt.reconcile_waiters.discard(wait_evt)
                assert any(e["slug"] == "scout-bridge" for e in list_wiki_entries(rt))

        asyncio.run(_run_slm())
        assert state["chat"] >= 1

        chat_before_no_slm = int(state["chat"])
        cfg_no_slm = replace(
            _cfg(tmp_path / "no_slm"),
            base_url=state["base_url"],
            qa_model="",
            wiki_root=tmp_path / "no_slm" / "wiki",
        )
        assert cfg_no_slm.corpus_root is not None and cfg_no_slm.wiki_root is not None
        cfg_no_slm.corpus_root.mkdir(parents=True)
        cfg_no_slm.wiki_root.mkdir(parents=True)
        for idx in range(4):
            (cfg_no_slm.corpus_root / f"doc_{idx}.md").write_text(
                f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
                encoding="utf-8",
            )

        async def _run_no_slm() -> None:
            async with runtime_lifespan(
                cfg_no_slm, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=None
            ) as rt:
                assert rt.lm is None and rt.scout_queue is None
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert "card_queued" not in payload

        asyncio.run(_run_no_slm())
        assert state["chat"] == chat_before_no_slm
    finally:
        chat_gate.set()
        srv.shutdown()
        srv.server_close()


def test_scout_stale_filtering_mixed_sources_and_lm_sem_serialization(tmp_path: Path) -> None:
    hold_reingest = threading.Event()
    hold_reingest.set()

    def guarded_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("STALE_DISK_EDIT" in t for t in texts):
            hold_reingest.wait(timeout=10.0)
        return topic_embed(
            texts,
            dim=64,
            topics=(DEFAULT_TOPICS[0], DEFAULT_TOPICS[2], DEFAULT_TOPICS[1]),
            noise_scale=0.005,
        )

    scout_ran = threading.Event()

    def _mixed_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        scout_ran.set()
        cids = list(
            dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", json.dumps(req.get("messages", []))))
        )
        assert len(cids) >= 2, "Expected >=2 fresh [chunk_id=<int>] in scout prompt"
        fields = {
            "slug": "mixed-scout-card",
            "pref_label": "Mixed Scout Card",
            "scope": "Fresh rover telemetry synthesis.",
            "alt_labels": "shared rover telemetry, fresh apollo",
            "kind": "concept",
            "body": f"Synthesized strictly from fresh sources [chunk_id={cids[0]}] [chunk_id={cids[-1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_mixed_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "mixed_scout"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "mixed_scout" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        stale_file = cfg.corpus_root / "doc_stale.md"
        fresh_file = cfg.corpus_root / "doc_fresh.md"
        stale_file.write_text(
            "# Stale\nQuasarStaleOnly QuasarStaleOnly orbital booster valve specification.\n", encoding="utf-8"
        )
        fresh_file.write_text(
            "# Fresh\nSharedRoverTelemetry SharedRoverTelemetry apollo lunar moon commander.\n", encoding="utf-8"
        )
        for idx in range(6):
            (cfg.corpus_root / f"extra_{idx}.md").write_text(
                f"# Extra {idx}\nApollo lunar orbital booster valve archive record {idx}.\n",
                encoding="utf-8",
            )

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=guarded_embed, lm=create_lm(cfg)
            ) as rt:
                # 1. Corrupt stale_file on disk while holding live re-ingest; all-stale recall must NOT queue scout.
                hold_reingest.clear()
                stale_file.write_text("# Stale\nSTALE_DISK_EDIT breaks fingerprint match.\n", encoding="utf-8")
                all_stale_payload = await arecall_payload(rt, "QuasarStaleOnly", top_k=1)
                assert all_stale_payload["results"][0]["source"]["rel_posix_path"] == "doc_stale.md"
                assert all_stale_payload["results"][0].get("stale") is True
                assert "card_queued" not in all_stale_payload
                await asyncio.sleep(0.15)
                assert state["chat"] == 0

                # 2. Mixed fresh+stale passages: hold async_lm_sem to verify scout serializes on lm_sem,
                #    then verify persisted card cites ONLY fresh_file.
                _, lm_sem = rt_state.ensure_async_primitives(rt)
                await lm_sem.acquire()
                try:
                    mixed_payload = await arecall_payload(
                        rt, "QuasarStaleOnly SharedRoverTelemetry orbital apollo", top_k=2
                    )
                    rels = {r["source"]["rel_posix_path"]: r.get("stale", False) for r in mixed_payload["results"]}
                    assert rels == {"doc_stale.md": True, "doc_fresh.md": False}
                    assert mixed_payload["card_queued"] is True
                    await asyncio.sleep(0.15)
                    assert state["chat"] == 0
                finally:
                    lm_sem.release()
                assert await asyncio.to_thread(scout_ran.wait, 5.0)
                hold_reingest.set()

                wait_evt = asyncio.Event()
                rt.reconcile_waiters.add(wait_evt)
                try:
                    deadline = time.monotonic() + 15.0
                    while "wiki:mixed-scout-card.md" not in get_retrieval_index(rt).doc_titles:
                        remaining = deadline - time.monotonic()
                        assert remaining > 0, "Mixed-source scout card was not indexed in time"
                        wait_evt.clear()
                        await asyncio.wait_for(wait_evt.wait(), timeout=remaining)
                finally:
                    rt.reconcile_waiters.discard(wait_evt)

                assert state["chat"] >= 1
                entries = {e["slug"]: e for e in list_wiki_entries(rt)}
                assert "mixed-scout-card" in entries
                src_paths = [s["rel_path"] for s in entries["mixed-scout-card"]["sources"]]
                assert "doc_fresh.md" in src_paths and "doc_stale.md" not in src_paths

        asyncio.run(_run())
    finally:
        hold_reingest.set()
        srv.shutdown()
        srv.server_close()


def test_scout_error_handling_propagates_failures_and_records_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from dspy.lm15 import LM15Error

    cfg = replace(
        _cfg(tmp_path / "scout_errors"),
        base_url="http://127.0.0.1:1/v1",
        wiki_root=tmp_path / "scout_errors" / "wiki",
        api_key="secret-scout-err-key",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    for idx in range(4):
        (cfg.corpus_root / f"doc_{idx}.md").write_text(
            f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
            encoding="utf-8",
        )

    lm = create_lm(cfg)
    failures: tuple[tuple[type[Exception], Exception], ...] = (
        (YawRuntimeError, YawRuntimeError("MODEL_ERROR", "transient scout failure secret-scout-err-key")),
        (DSPyError, DSPyError("malformed dspy output")),
        (LM15Error, LM15Error("lm15 failure")),
        (OSError, OSError("disk full")),
        (TimeoutError, TimeoutError("lm timeout")),
        (ValueError, ValueError("bad scout value")),
        (TypeError, TypeError("unexpected scout bug")),
    )

    runtime_logger = logging.getLogger("yaw.runtime")
    runtime_logger.addHandler(caplog.handler)
    caplog.set_level(logging.ERROR, logger="yaw.runtime")
    try:
        # 1. Full live=True E2E failure propagation + secret redaction + wait_for_scout_idle re-raise
        live_cls, live_exc = failures[0]
        caplog.clear()
        monkeypatch.setattr(rt_scout, "synthesize_scout_card", lambda *_a, **_kw: (_ for _ in ()).throw(live_exc))

        async def _run_live_fail() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                assert rt.scout_queue is not None
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert payload["card_queued"] is True
                with pytest.raises(live_cls):
                    await wait_for_scout_idle(rt, timeout=5.0)
                assert rt.lifecycle == "error"
                assert rt.last_error is not None
                assert live_cls.__name__ in rt.last_error
                assert "secret-scout-err-key" not in rt.last_error

        with pytest.raises(live_cls):
            asyncio.run(_run_live_fail())
        errors = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.ERROR]
        assert any(f"Fatal wiki scout worker error: {live_cls.__name__}:" in msg for msg in errors)

        # 2. Remaining exception types via run_scout_worker on a single live=False runtime
        cfg_worker = replace(cfg, workspace_root=tmp_path / "scout_errors_worker")

        async def _run_worker_failures() -> None:
            async with runtime_lifespan(
                cfg_worker, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=lm, enable_scout=False
            ) as rt:
                idx = get_retrieval_index(rt)
                assert cfg_worker.corpus_root is not None and cfg_worker.db_path is not None
                hits = hydrate_chunk_ids(
                    idx, [(int(idx.chunk_ids[0]), 1.0)], cfg_worker.corpus_root, conn=cfg_worker.db_path
                )
                for exc_cls, exc_obj in failures[1:]:
                    caplog.clear()
                    with rt.state_lock:
                        rt.lifecycle = "ready"
                        rt.last_error = None
                    monkeypatch.setattr(
                        rt_scout,
                        "synthesize_scout_card",
                        lambda *_a, _exc=exc_obj, **_kw: (_ for _ in ()).throw(_exc),
                    )
                    q: asyncio.Queue[yaw_runtime.ScoutQueueItem] = asyncio.Queue()
                    await q.put(("Apollo lunar telemetry", hits, (), rt.index_generation, None))
                    with pytest.raises(exc_cls):
                        await rt_scout.run_scout_worker(rt, q, lm, on_error=None)
                    assert rt.lifecycle == "error"
                    assert rt.last_error is not None and exc_cls.__name__ in rt.last_error
                    errs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.ERROR]
                    assert any(f"Fatal wiki scout worker error: {exc_cls.__name__}:" in msg for msg in errs)

        asyncio.run(_run_worker_failures())
    finally:
        runtime_logger.removeHandler(caplog.handler)


def _seed_lazy_librarian_corpus(cfg: Any) -> None:
    from cocoindex.connectorkits.fingerprint import fingerprint_str

    from yaw.wiki import WikiCardSource, write_wiki_card

    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    source_body = "# Core Spec\nApollo thruster primary valve operates at nominal pressure."
    (cfg.corpus_root / "core.md").write_text(source_body + "\n", encoding="utf-8")
    (cfg.corpus_root / "hop.md").write_text(
        "# Secondary Valve Hop\nSecondary bypass manifold links to Core Spec thruster assembly.\n",
        encoding="utf-8",
    )
    for k in range(3):
        (cfg.corpus_root / f"bg_{k}.md").write_text(
            f"# Archive {k}\nUnrelated calibration log entry {k}.\n",
            encoding="utf-8",
        )
    core_hash = fingerprint_str(source_body).hex()
    write_wiki_card(
        cfg.wiki_root,
        "human-fresh",
        "Human Fresh",
        "Authoritative human card mentioning Apollo thruster valve.",
        sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash=core_hash)],
    )
    write_wiki_card(
        cfg.wiki_root,
        "stale-target",
        "Stale Target",
        "Outdated card referencing drifted Apollo thruster file.",
        sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )


@pytest.fixture(scope="module")
def _ro_lazy_lib_rt(tmp_path_factory: pytest.TempPathFactory) -> Any:
    cfg = replace(_cfg(tmp_path_factory.mktemp("lazy_ro")), wiki_root=None)
    cfg = replace(cfg, wiki_root=cfg.workspace_root / "wiki")
    _seed_lazy_librarian_corpus(cfg)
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


def test_read_time_wiki_staleness_across_recall_chunk_neighbors_and_cite(
    _ro_lazy_lib_rt: tuple[asyncio.Runner, YawRuntime],
) -> None:
    runner, rt = _ro_lazy_lib_rt

    async def _verify_read_time_staleness() -> None:
        rec = await arecall_payload(rt, "Outdated card referencing drifted Apollo", top_k=5)
        stale_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "wiki:stale-target.md"]
        fresh_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "wiki:human-fresh.md"]
        assert stale_hits and stale_hits[0].get("stale") is True and stale_hits[0]["text"] == ""
        if fresh_hits:
            assert "stale" not in fresh_hits[0]
        stale_cid = int(stale_hits[0]["chunk_id"])
        read_stale = await aread_chunk_payload(rt, stale_cid)
        assert read_stale["results"][0].get("stale") is True and read_stale["results"][0]["text"] == ""
        fresh_cid = next(
            int(rt.retrieval_index.chunk_ids[i])
            for i in range(rt.retrieval_index.size)
            if rt.retrieval_index.rel_path_at(i) == "core.md"
        )
        neighbors = await aexpand_neighbors_payload(rt, fresh_cid, top_k=6)
        assert all(
            item.get("stale") is True and item["text"] == ""
            for item in neighbors["results"]
            if item["source"]["rel_posix_path"] == "wiki:stale-target.md"
        )
        with pytest.raises(YawRuntimeError) as exc_trans_stale:
            await write_wiki_and_sync(
                rt,
                slug="cite-stale-wiki",
                title="Cite Stale Wiki",
                body="Depends on drifted card.",
                source_chunk_ids=[stale_cid],
            )
        assert exc_trans_stale.value.code == "CONSISTENCY_ERROR"

    runner.run(_verify_read_time_staleness())


def test_prepare_scout_context_hydrates_excludes_stale_and_caps_budget(
    _ro_lazy_lib_rt: tuple[asyncio.Runner, YawRuntime],
) -> None:
    runner, rt = _ro_lazy_lib_rt

    async def _verify_prepare_context() -> None:
        cfg = rt.config
        assert cfg.corpus_root is not None and cfg.db_path is not None
        idx = rt.retrieval_index
        fresh_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "core.md")
        hop_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "hop.md")
        stale_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "wiki:stale-target.md")
        top_hp = hydrate_chunk_ids(idx, [(fresh_cid, 1.0)], cfg.corpus_root, conn=cfg.db_path)
        ctx_passages, ctx_slugs, ctx_titles = prepare_scout_context(rt, top_hp, ((hop_cid, 0.8), (stale_cid, 0.7)))
        ctx_rels = [hp.pointer.rel_posix_path for hp in ctx_passages]
        assert "core.md" in ctx_rels and "hop.md" in ctx_rels
        assert "wiki:stale-target.md" not in ctx_rels
        assert {"human-fresh", "stale-target"} <= set(ctx_slugs)
        assert ctx_titles.get(fresh_cid) == "Core Spec"
        assert ctx_titles.get(hop_cid) == "Secondary Valve Hop"

        budget = max(cfg.chunk_size * 2, 2000)
        oversized_hp = replace(top_hp[0], text="X" * (budget + 500))
        bounded_passages, _, _ = prepare_scout_context(rt, [oversized_hp], ((hop_cid, 0.8),))
        assert all(len(hp.text) <= budget for hp in bounded_passages)
        assert len(bounded_passages[0].text) == budget

    runner.run(_verify_prepare_context())


def test_live_scout_dedup_nonclobber_gen_bump_and_lagging_recall(tmp_path: Path) -> None:
    from yaw.wiki import read_wiki_card

    prompts_seen: list[str] = []
    replies: list[dict[str, str]] = []

    def _chat_handler(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        prompts_seen.append(msgs_json)
        assert replies, "Unexpected scout LM call with exhausted reply script"
        fields = dict(replies.pop(0))
        if "[chunk_id=" not in fields["body"]:
            cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]\s+\((?!wiki:)", msgs_json)))
            assert len(cids) >= 2, f"Expected >=2 primary [chunk_id=<int>] in scout prompt: {msgs_json}"
            fields["body"] = f"{fields['body']} [chunk_id={cids[0]}] [chunk_id={cids[-1]}]"
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_chat_handler)
    try:
        cfg = replace(
            _cfg(tmp_path / "lazy_scout"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "lazy_scout" / "wiki",
        )
        _seed_lazy_librarian_corpus(cfg)
        assert cfg.wiki_root is not None
        wiki_dir = cfg.wiki_root

        async def _verify_scout_lifecycle() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                assert rt.scout_queue is not None
                replies.append(
                    {
                        "slug": "human-fresh",
                        "pref_label": "Scout Overwrite Attempt",
                        "scope": "none",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": "OVERWRITE_SHOULD_BE_BLOCKED",
                    }
                )
                q1 = "Outdated card referencing drifted Apollo"
                p1 = await arecall_payload(rt, q1, top_k=3)
                assert p1.get("card_queued") is True
                p1_dup = await arecall_payload(rt, q1.upper(), top_k=3)
                assert "card_queued" not in p1_dup
                await wait_for_scout_idle(rt, timeout=10.0)
                assert "OVERWRITE_SHOULD_BE_BLOCKED" not in read_wiki_card(wiki_dir, "human-fresh")
                assert "Authoritative human card" in read_wiki_card(wiki_dir, "human-fresh")
                assert "human-fresh" in prompts_seen[-1]

                replies.append(
                    {
                        "slug": "bogus-cite",
                        "pref_label": "Bogus Cite",
                        "scope": "none",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": "Claims phantom source [chunk_id=999999].",
                    }
                )
                p_bogus = await arecall_payload(rt, "Calibration log entry manifold booster", top_k=1)
                assert p_bogus.get("card_queued") is True
                await wait_for_scout_idle(rt, timeout=10.0)
                assert not (wiki_dir / "bogus-cite.md").exists()

                gen_before = rt.index_generation
                assert cfg.corpus_root is not None
                (cfg.corpus_root / "gen_bump.md").write_text(
                    "# Gen Bump\nGeneration bump forces scout dedup cache reset.\n",
                    encoding="utf-8",
                )
                deadline = time.monotonic() + 15.0
                while rt.index_generation == gen_before:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.05)

                replies.append(
                    {
                        "slug": "stale-target",
                        "pref_label": "Refreshed Stale Target",
                        "scope": "Refreshed synthesis note.",
                        "alt_labels": "drifted apollo alias",
                        "kind": "synthesis",
                        "body": "Refreshed grounded synthesis from current core.",
                    }
                )
                p1_after_bump = await arecall_payload(rt, q1, top_k=3)
                assert p1_after_bump.get("card_queued") is True
                await wait_for_scout_idle(rt, timeout=15.0)
                assert "Refreshed grounded synthesis" in read_wiki_card(wiki_dir, "stale-target")

                chat_count_before_obsolete = int(state["chat"])
                seen_gen_before = rt.scout_seen_gen
                seen_queries_before = set(rt.scout_seen_queries)
                assert rt.lm is not None
                await rt_scout.process_scout_item(rt, ("obsolete gen", (), (), 0, None), rt.lm)
                assert state["chat"] == chat_count_before_obsolete

                assert cfg.db_path is not None
                db_path_lag = cfg.db_path
                corpus_root_lag = cfg.corpus_root

                async def _lagging_arecall_core(
                    *_a: Any, **_kw: Any
                ) -> tuple[Any, Any, tuple[Any, ...], dict[int, str], int]:
                    hp_lag = hydrate_chunk_ids(
                        get_retrieval_index(rt),
                        [(int(rt.retrieval_index.chunk_ids[0]), 1.0)],
                        corpus_root_lag,
                        conn=db_path_lag,
                        wiki_root=wiki_dir,
                    )[0]
                    sr_lag = yaw_runtime.SearchResult(
                        ((int(rt.retrieval_index.chunk_ids[0]), 0.1),), -1.0, 0.1, 0.1, 1.0, 1
                    )
                    return get_retrieval_index(rt), sr_lag, (hp_lag,), {}, 0

                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(rt_recall, "_arecall_core", _lagging_arecall_core)
                    lag_payload = await arecall_payload(rt, "lagging gen zero query", top_k=1)
                assert "card_queued" not in lag_payload
                assert rt.scout_seen_gen == seen_gen_before
                assert rt.scout_seen_queries == seen_queries_before

        asyncio.run(_verify_scout_lifecycle())
    finally:
        srv.shutdown()
        srv.server_close()


def test_burst_scout_writes_all_cards_across_index_generation_bumps_and_queue_full_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    burst_count = 6
    burst_topics: tuple[tuple[str, ...], ...] = tuple(
        (f"bursttoken{i}", f"sector{i}", f"module{i}") for i in range(burst_count)
    ) + (("calibration", "mineral", "archive", "telemetry"),)

    def _burst_embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=64, topics=burst_topics, weight=0.6, noise_scale=0.05)

    chat_gate = threading.Event()
    gen_state: dict[str, Any] = {"rt": None, "gen_initial": 0, "calls": 0}

    def _burst_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        chat_gate.wait(timeout=15.0)
        call_idx = gen_state["calls"]
        gen_state["calls"] += 1
        # Wait on the 2nd scout item until CocoIndex live-syncs card 0 and bumps index_generation
        if call_idx == 1 and (rt_obj := gen_state["rt"]) is not None:
            deadline = time.monotonic() + 15.0
            while rt_obj.index_generation <= gen_state["gen_initial"] and time.monotonic() < deadline:
                time.sleep(0.05)
        msgs_blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", msgs_blob)))
        assert len(cids) >= 2, f"Expected >=2 [chunk_id=<int>] in scout prompt: {msgs_blob}"
        m_tok = re.search(r"bursttoken(\d+)", msgs_blob, re.IGNORECASE)
        idx = int(m_tok.group(1)) if m_tok is not None else call_idx
        fields = {
            "slug": f"burst-card-{idx}",
            "pref_label": f"Burst Card {idx}",
            "scope": f"Burst topic {idx} note.",
            "alt_labels": f"burst alias {idx}, bursttoken{idx}",
            "kind": "concept",
            "body": f"Grounded burst synthesis for topic {idx} [chunk_id={cids[0]}] [chunk_id={cids[-1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_burst_chat)
    try:
        cfg_default = _cfg(tmp_path / "burst_default", queue_maxsize=32, wiki_root=tmp_path / "burst_default" / "wiki")
        assert cfg_default.corpus_root is not None and cfg_default.wiki_root is not None
        cfg_default.corpus_root.mkdir(parents=True)
        cfg_default.wiki_root.mkdir(parents=True)
        for idx in range(burst_count):
            (cfg_default.corpus_root / f"burst_{idx}.md").write_text(
                f"# Burst Topic {idx}\n"
                f"Calibration mineral archive telemetry bursttoken{idx} in sector{idx} module{idx}.\n",
                encoding="utf-8",
            )
        # Distractor docs ensure weak certainty triggers scouting for all burst queries
        for d in range(8):
            (cfg_default.corpus_root / f"bg_{d}.md").write_text(
                f"# Archive {d}\nCalibration mineral archive telemetry log entry {d}.\n",
                encoding="utf-8",
            )
        cfg = replace(cfg_default, base_url=state["base_url"])

        async def _verify_burst() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=_burst_embed, lm=create_lm(cfg)
            ) as rt:
                assert rt.scout_queue is not None
                assert rt.scout_queue.maxsize == 128
                gen_initial = rt.index_generation
                gen_state["rt"] = rt
                gen_state["gen_initial"] = gen_initial

                # QueueFull logs explicit warning and does not poison scout_seen_queries
                # Run before burst writes while wiki_root is empty so no watcher reload races gen_initial
                orig_q = rt.scout_queue
                tiny_q: asyncio.Queue[yaw_runtime.ScoutQueueItem] = asyncio.Queue(maxsize=1)
                tiny_q.put_nowait(("dummy", (), (), gen_initial, None))
                rt.scout_queue = tiny_q
                runtime_logger = logging.getLogger("yaw.runtime")
                caplog.clear()
                caplog.set_level(logging.WARNING, logger="yaw.runtime")
                runtime_logger.addHandler(caplog.handler)
                try:
                    full_query = "calibration mineral archive telemetry"
                    full_payload = await arecall_payload(rt, full_query, top_k=1)
                    assert "card_queued" not in full_payload
                    assert full_query.casefold() not in rt.scout_seen_queries
                    assert any(
                        "Scout queue full (maxsize=1); skipped query." in rec.getMessage()
                        for rec in caplog.records
                        if rec.levelno == logging.WARNING
                    )
                finally:
                    runtime_logger.removeHandler(caplog.handler)
                    rt.scout_queue = orig_q

                # Queue all 6 burst queries while scout worker is gated on item 0
                for idx in range(burst_count):
                    payload = await arecall_payload(
                        rt, f"calibration mineral archive telemetry bursttoken{idx}", top_k=1
                    )
                    assert payload.get("card_queued") is True, f"Query {idx} was not queued: {payload}"
                assert rt.scout_queue.qsize() >= burst_count - 1

                chat_gate.set()
                assert await wait_for_scout_idle(rt, timeout=30.0) is True
                assert rt.index_generation > gen_initial

                assert cfg.wiki_root is not None
                titles = get_retrieval_index(rt).doc_titles
                for idx in range(burst_count):
                    assert (cfg.wiki_root / f"burst-card-{idx}.md").is_file()
                    assert f"wiki:burst-card-{idx}.md" in titles
                assert lint_wiki(cfg).ok is True

                # await_wiki_paths_synced raises rt.pipeline.error on raw: paths when raise_on_failure=True
                rt.pipeline.error = YawRuntimeError("CONSISTENCY_ERROR", "raw sync boom")
                try:
                    with pytest.raises(YawRuntimeError, match="raw sync boom"):
                        await rt_scout.await_wiki_paths_synced(
                            rt,
                            (make_raw_rel_path("raw_boom.md"),),
                            1.0,
                            asyncio.Event(),
                            raise_on_failure=True,
                        )
                finally:
                    rt.pipeline.error = None

        asyncio.run(_verify_burst())
    finally:
        chat_gate.set()
        srv.shutdown()
        srv.server_close()


def test_runtime_lifespan_preserves_compiled_scout_instructions_without_tool_names(tmp_path: Path) -> None:
    scout_path = tmp_path / "compiled_scout.json"
    custom_instr = "Synthesize concise SKOS bridging notes grounded in verified passage IDs."
    compiled_pred = build_scout_predictor()
    assert compiled_pred.react.signature is not None
    compiled_pred.react.signature = compiled_pred.react.signature.with_instructions(custom_instr)
    compiled_pred.save(str(scout_path))

    captured_prompts: list[str] = []
    topics = (("xenon", "cryostat", "aperture"), ("distract", "archive", "padding"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=2.0, noise_scale=0.01)

    def _chat(_call_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        captured_prompts.append("\n".join(str(m.get("content", "")) for m in msgs))
        first_user = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", first_user)))
        assert len(cids) >= 2
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "compiled-instr-card",
                        "pref_label": "Xenon Cryostat Aperture",
                        "scope": "Supercooled propulsion telemetry control.",
                        "alt_labels": "quantum xenon telemetry",
                        "kind": "concept",
                        "body": (
                            f"Xenon cryostat aperture regulates telemetry [chunk_id={cids[0]}] [chunk_id={cids[-1]}]."
                        ),
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "ws"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "ws" / "wiki",
            compiled_scout_path=scout_path,
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "xenon.md").write_text(
            "# Xenon Cryostat\nXenon cryostat aperture regulates supercooled propulsion telemetry.\n",
            encoding="utf-8",
        )
        for idx in range(9):
            (cfg.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive Padding {idx}\nTelemetry calibration archive record {idx}.\n",
                encoding="utf-8",
            )

        async def _verify() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=_embed, lm=create_lm(cfg)) as rt:
                assert rt.scout_predictor is not None
                assert set(getattr(rt.scout_predictor, "tools", ())) >= {
                    "search_passages",
                    "lexical_grep",
                    "expand_neighbors",
                    "read_chunk",
                    "submit",
                }
                assert rt.scout_predictor.react.signature is not None
                assert rt.scout_predictor.react.signature.instructions == custom_instr

                dspy_tools, active_pred = rt_scout._build_scout_dspy_tools_and_predictor(rt, rt.scout_predictor)
                assert len(dspy_tools) == 4
                assert active_pred is not None and active_pred.react.signature is not None
                assert active_pred.react.signature.instructions == custom_instr

                no_tool_pred = build_scout_predictor()
                assert no_tool_pred.react.signature is not None
                no_tool_pred.react.signature = no_tool_pred.react.signature.with_instructions("Toolless instruction.")
                no_tool_pred.react.demos = [{"query": "q", "reasoning": "r"}]
                _, fallback_pred = rt_scout._build_scout_dspy_tools_and_predictor(rt, no_tool_pred)
                assert fallback_pred is not None and fallback_pred.react.signature is not None
                assert fallback_pred.react.signature.instructions != "Toolless instruction."
                for tool_name in ("search_passages", "lexical_grep", "expand_neighbors", "read_chunk"):
                    assert tool_name in fallback_pred.react.signature.instructions
                assert fallback_pred.react.demos == no_tool_pred.react.demos

                payload = await arecall_payload(rt, "quantum xenon telemetry", top_k=2, allow_scout=True)
                assert payload.get("card_queued") is True
                assert await wait_for_scout_idle(rt, timeout=15.0) is True

        asyncio.run(_verify())
        assert captured_prompts
        assert custom_instr in captured_prompts[0]
        assert (cfg.wiki_root / "compiled-instr-card.md").is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_scout_survives_concurrent_corpus_edit_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _chat_handler(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        m = re.search(r"\[chunk_id=(\d+)\]", msgs_json)
        cid = int(m.group(1)) if m is not None else 1
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": f"concurrent-card-{cid}",
                        "pref_label": "Concurrent Card",
                        "scope": "Concurrent source test note.",
                        "alt_labels": "concurrent alias",
                        "kind": "concept",
                        "body": f"Grounded reference [chunk_id={cid}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_chat_handler)
    try:
        cfg = replace(
            _cfg(tmp_path / "concurrent_scout"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "concurrent_scout" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
        wiki_dir = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_dir.mkdir(parents=True)
        alpha_path = cfg.corpus_root / "alpha.md"
        beta_path = cfg.corpus_root / "beta.md"
        alpha_path.write_text(
            "# Alpha Cryostat\nApollo lunar moon module regulates cryogenic purge.\n",
            encoding="utf-8",
        )
        beta_path.write_text(
            "# Beta Turbine\nQuartz arctic turbine telemetry manifold operates normally.\n",
            encoding="utf-8",
        )
        for idx in range(4):
            (cfg.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive {idx}\nGeology basalt limestone survey entry {idx}.\n",
                encoding="utf-8",
            )

        async def _verify() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                loop = asyncio.get_running_loop()
                _, lm_sem = rt_state.ensure_async_primitives(rt)
                context_prepared = asyncio.Event()
                orig_prepare = rt_scout.prepare_scout_context

                def _spy_prepare(
                    active_rt: YawRuntime,
                    passages: Any,
                    next_candidates: Any,
                ) -> tuple[Any, Any, Any]:
                    out = orig_prepare(active_rt, passages, next_candidates)
                    loop.call_soon_threadsafe(context_prepared.set)
                    return out

                monkeypatch.setattr(rt_scout, "prepare_scout_context", _spy_prepare)

                # Capture pre-edit passages to verify prepare_scout_context filters superseded chunks too
                pre_idx = get_retrieval_index(rt)
                alpha_cid = next(
                    int(pre_idx.chunk_ids[i]) for i in range(pre_idx.size) if pre_idx.rel_path_at(i) == "alpha.md"
                )
                assert cfg.corpus_root is not None and cfg.db_path is not None
                stale_alpha_hp = hydrate_chunk_ids(pre_idx, [(alpha_cid, 1.0)], cfg.corpus_root, conn=cfg.db_path)

                # 1. Hold async_lm_sem mid-flight while alpha.md is edited and reindexed (generation bump)
                gen_before = rt.index_generation
                await lm_sem.acquire()
                try:
                    p1 = await arecall_payload(rt, "armstrong commander", top_k=1)
                    assert p1.get("card_queued") is True
                    assert p1["results"][0]["source"]["rel_posix_path"] == "alpha.md"
                    await asyncio.wait_for(context_prepared.wait(), timeout=5.0)

                    alpha_path.write_text(
                        "# Alpha Cryostat\nOrbital booster valve specification regulates pressure.\n",
                        encoding="utf-8",
                    )
                    deadline = time.monotonic() + 15.0
                    while rt.index_generation == gen_before:
                        assert time.monotonic() < deadline
                        await asyncio.sleep(0.05)
                finally:
                    lm_sem.release()

                assert await wait_for_scout_idle(rt, timeout=15.0) is True
                assert rt.lifecycle == "ready"
                assert rt.last_error is None
                assert not (wiki_dir / f"concurrent-card-{alpha_cid}.md").exists()

                # Superseded passage from earlier generation is filtered out by prepare_scout_context
                superseded_passages, _, _ = orig_prepare(rt, stale_alpha_hp, ())
                assert superseded_passages == ()

                # 2. Hold async_lm_sem mid-flight while alpha.md is deleted before persistence
                context_prepared.clear()
                await lm_sem.acquire()
                try:
                    p2 = await arecall_payload(rt, "emergency calibration", top_k=1)
                    assert p2.get("card_queued") is True
                    assert p2["results"][0]["source"]["rel_posix_path"] == "alpha.md"
                    await asyncio.wait_for(context_prepared.wait(), timeout=5.0)
                    alpha_path.unlink()
                finally:
                    lm_sem.release()

                assert await wait_for_scout_idle(rt, timeout=15.0) is True
                assert rt.lifecycle == "ready"
                assert rt.last_error is None

                # Tier-0 recall keeps serving cleanly after concurrent scout skips
                live_recall = await arecall_payload(rt, "Quartz arctic turbine", top_k=2, allow_scout=False)
                assert any(r["source"]["rel_posix_path"] == "beta.md" for r in live_recall["results"])

        asyncio.run(_verify())
    finally:
        srv.shutdown()
        srv.server_close()


async def _wait_index_gen_advance(rt: YawRuntime, prev_gen: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while rt.index_generation <= prev_gen and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert rt.index_generation > prev_gen, f"last_error={rt.last_error}"


def test_gate7_aheal_stale_wiki_bounds(tmp_path: Path) -> None:
    def _heal_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert cids
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "healed-card",
                        "pref_label": "Healed Card",
                        "scope": "Healed wiki note.",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": f"Healed [chunk_id={cids[0]}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_heal_chat)
    try:
        cfg = _cfg(
            tmp_path / "heal",
            base_url=state["base_url"],
            wiki_root=tmp_path / "heal" / "wiki",
            corpus_root=tmp_path / "heal" / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        sa = cfg.corpus_root / "sa.md"
        sb = cfg.corpus_root / "sb.md"
        sc = cfg.corpus_root / "sc.md"
        sa.write_text("# Src A\nGlacier fjord initial A.\n", encoding="utf-8")
        sb.write_text("# Src B\nCobalt rover initial B.\n", encoding="utf-8")
        sc.write_text("# Src C\nQuartz turbine reserve C.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid_a = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sa.md")
                cid_b = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sb.md")
                cid_c = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "sc.md")
                await write_wiki_and_sync(
                    rt,
                    slug="heal-a",
                    title="Heal Card A",
                    body=f"A [chunk_id={cid_a}] [chunk_id={cid_c}].",
                    source_chunk_ids=[cid_a, cid_c],
                    wait_for_sync=False,
                )
                await write_wiki_and_sync(
                    rt,
                    slug="heal-b",
                    title="Heal Card B",
                    body=f"B [chunk_id={cid_b}] [chunk_id={cid_c}].",
                    source_chunk_ids=[cid_b, cid_c],
                    wait_for_sync=True,
                )
                gen = rt.index_generation
                sa.write_text("# Src A\nGlacier fjord updated much longer text A.\n", encoding="utf-8")
                await _wait_index_gen_advance(rt, gen)
                gen_b = rt.index_generation
                sb.write_text("# Src B\nCobalt rover updated much longer text B.\n", encoding="utf-8")
                await _wait_index_gen_advance(rt, gen_b)
                res1 = await yaw_runtime.aheal_stale_wiki(rt, max_cards=1)
                assert len(res1["queued"]) == 1 and len(res1["skipped"]) == 1 and res1["ok"] is False
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert not lint_wiki(cfg).ok
                res2 = await yaw_runtime.aheal_stale_wiki(rt, max_cards=5)
                assert len(res2["queued"]) == 1 and res2["skipped"] == []
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert lint_wiki(cfg).ok

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_aheal_stale_wiki_tier0_skip(tmp_path: Path) -> None:
    cfg_t0 = _cfg(
        tmp_path / "t0", qa_model="", wiki_root=tmp_path / "t0" / "wiki", corpus_root=tmp_path / "t0" / "corpus"
    )
    assert cfg_t0.corpus_root is not None
    cfg_t0.corpus_root.mkdir(parents=True)
    s0 = cfg_t0.corpus_root / "s0.md"
    s0.write_text("# S0\nGlacier note.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg_t0, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt0:
            idx0 = get_retrieval_index(rt0)
            c0 = int(idx0.chunk_ids[0])
            await write_wiki_and_sync(
                rt0,
                slug="stale-t0",
                title="Stale T0",
                body=f"T0 [chunk_id={c0}].",
                source_chunk_ids=[c0],
                wait_for_sync=False,
            )
            s0.write_text("# S0\nGlacier edited.\n", encoding="utf-8")
            res_t0 = await yaw_runtime.aheal_stale_wiki(rt0, max_cards=5)
            assert res_t0["queued"] == [] and res_t0["skipped"] == ["stale-t0.md"] and res_t0["ok"] is False

    asyncio.run(_run())


def test_heal_card_marked_stale_pins_drifted_slug_and_handles_reserved_prefix_h1(tmp_path: Path) -> None:
    def _heal_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert cids
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "drifted-duplicate-slug",
                        "pref_label": "Apollo Alpha Healed",
                        "scope": "Replaces drifted alpha source card.",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": f"Healed card body citing [chunk_id={cids[0]}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_heal_chat)
    try:
        cfg = _cfg(
            tmp_path / "heal_marked",
            base_url=state["base_url"],
            wiki_root=tmp_path / "heal_marked" / "wiki",
            corpus_root=tmp_path / "heal_marked" / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        wiki_root = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "src_a.md").write_text(
            "# Src Alpha\nGlacier fjord orbital booster note.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid_a = int(idx.chunk_ids[0])
                await write_wiki_and_sync(
                    rt,
                    slug="original-card",
                    title="task: question answering | query: Alpha Card",
                    body=f"Initial body [chunk_id={cid_a}].",
                    source_chunk_ids=[cid_a],
                    wait_for_sync=True,
                )
                orig_path = wiki_root / "original-card.md"
                raw_text = orig_path.read_text(encoding="utf-8")
                marked_text = raw_text.replace("stale: false", "stale: true", 1)
                assert "stale: true" in marked_text
                orig_path.write_text(marked_text, encoding="utf-8")
                assert not lint_wiki(cfg).ok

                res = await yaw_runtime.aheal_stale_wiki(rt, max_cards=5)
                assert res["queued"] == ["original-card.md"]
                assert res["skipped"] == []
                assert await wait_for_scout_idle(rt, timeout=20.0)
                assert lint_wiki(cfg).ok
                assert not (wiki_root / "drifted-duplicate-slug.md").exists()
                healed_text = orig_path.read_text(encoding="utf-8")
                assert "stale: true" not in healed_text
                assert "# Apollo Alpha Healed" in healed_text

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_duplicate_h1_heal_cards_and_recall_do_not_collide_or_hijack(tmp_path: Path, monkeypatch: Any) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = _cfg(tmp_path / "dup_h1", base_url=state["base_url"], wiki_root=tmp_path / "dup_h1" / "wiki")
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "src1.md").write_text("# Source One\nIon valve primary telemetry.\n", encoding="utf-8")
        (cfg.corpus_root / "src2.md").write_text("# Source Two\nSolar vane backup telemetry.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                cid1 = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "src1.md")])
                cid2 = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "src2.md")])
                db_path, corpus_root, wiki_root = rt_state.resolve_rt_paths(rt)
                assert wiki_root is not None

                await write_wiki_and_sync(
                    rt, slug="card-one", title="Shared H1", body=f"One [chunk_id={cid1}].", source_chunk_ids=[cid1]
                )
                await write_wiki_and_sync(
                    rt, slug="card-two", title="Shared H1", body=f"Two [chunk_id={cid2}].", source_chunk_ids=[cid2]
                )
                p_one = wiki_root / "card-one.md"
                p_two = wiki_root / "card-two.md"
                p_one.write_text(
                    p_one.read_text(encoding="utf-8").replace("stale: false", "stale: true", 1), encoding="utf-8"
                )
                p_two.write_text(
                    p_two.read_text(encoding="utf-8").replace("stale: false", "stale: true", 1), encoding="utf-8"
                )

                conn = get_ro_conn(rt, db_path)
                q_vec = np.asarray(topic_embed(["Shared H1"])[0], dtype=np.float32)
                item1 = rt_wiki_heal.build_heal_item_sync(
                    rt,
                    idx,
                    rt.index_generation,
                    db_path,
                    corpus_root,
                    wiki_root,
                    None,
                    "card-one.md",
                    "Shared H1",
                    ("src1.md",),
                    q_vec,
                )
                item2 = rt_wiki_heal.build_heal_item_sync(
                    rt,
                    idx,
                    rt.index_generation,
                    db_path,
                    corpus_root,
                    wiki_root,
                    None,
                    "card-two.md",
                    "Shared H1",
                    ("src2.md",),
                    q_vec,
                )
                assert item1 is not None and item1[4] == "card-one.md"
                assert item2 is not None and item2[4] == "card-two.md"

                # Regular recall with matching query "Shared H1" has heal_target_rel=None and cannot hijack heal targets
                hp1 = hydrate_chunk_ids(idx, [(cid1, 1.0)], corpus_root, conn=conn)
                regular_item: yaw_runtime.ScoutQueueItem = ("Shared H1", hp1, (), rt.index_generation, None)
                seen_pass1: list[Any] = []

                def _fake_scout(
                    _q: str,
                    _top: Any,
                    _lm: Any,
                    *,
                    pass1_top5_ids: Any = None,
                    **_kw: Any,
                ) -> tuple[str, str, str, str, tuple[int, ...]]:
                    seen_pass1.append(pass1_top5_ids)
                    return ("drifted-slug", "Healed H1", f"Healed [chunk_id={cid2}].", "concept", (cid2,))

                async def _allow_cf(*_a: Any, **_kw: Any) -> bool:
                    return True

                monkeypatch.setattr(rt_scout, "synthesize_scout_card", _fake_scout)
                monkeypatch.setattr(rt_scout, "_passes_counterfactual_rerank", _allow_cf)
                rt.lifecycle = "ready"
                assert rt.lm is not None

                await rt_scout.process_scout_item(rt, regular_item, rt.lm)
                await rt_scout.process_scout_item(rt, item1, rt.lm)
                await rt_scout.process_scout_item(rt, item2, rt.lm)

                # Regular recall kept novelty gate while both heal items pinned their exact files
                assert seen_pass1[0] == frozenset({cid1})
                assert seen_pass1[1] is None and seen_pass1[2] is None
                assert "stale: false" in p_one.read_text(encoding="utf-8")
                assert "stale: false" in p_two.read_text(encoding="utf-8")
                assert (wiki_root / "drifted-slug.md").is_file()

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_find_pmi_citation_blindspots_excludes_cited_wiki_and_raw_and_is_deterministic(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path / "pmi_miner",
        qa_model="",
        wiki_root=tmp_path / "pmi_miner" / "wiki",
        raw_root=tmp_path / "pmi_miner" / "raw",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)

    # Uncited primary pair sharing rare bigram "cryogenic manifold"
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Cryostat\nPrimary system uses a cryogenic manifold for helium purge.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta Valve\nBackup loop routes cryogenic manifold exhaust to tank.\n", encoding="utf-8"
    )
    # Cited primary pair sharing rare bigram "orbital telemetry" (gamma cites Delta Spec title)
    (cfg.corpus_root / "gamma.md").write_text(
        "# Gamma Sensor\nSee Delta Spec for orbital telemetry calibration details.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "delta.md").write_text(
        "# Delta Spec\nDownlink transmits orbital telemetry frames every second.\n", encoding="utf-8"
    )
    # Wiki and raw docs sharing the same bigrams must be excluded cleanly
    (cfg.wiki_root / "wiki-note.md").write_text(
        "---\nstale: false\nsources: []\n---\n\n# Wiki Note\nSummary of cryogenic manifold and orbital telemetry.\n",
        encoding="utf-8",
    )
    (cfg.raw_root / "raw-note.md").write_text(
        "# Raw Scratch\nRaw capture of cryogenic manifold and orbital telemetry.\n", encoding="utf-8"
    )
    for idx in range(6):
        (cfg.corpus_root / f"bg_{idx}.md").write_text(
            f"# Archive {idx}\nGeology basalt limestone survey entry {idx}.\n", encoding="utf-8"
        )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            assert hasattr(yaw_runtime, "recall") is False
            idx = get_retrieval_index(rt)
            blindspots = find_pmi_citation_blindspots(idx, max_pairs=10)
            assert blindspots == find_pmi_citation_blindspots(idx, max_pairs=10)
            assert len(blindspots) == 1
            b = blindspots[0]
            assert (b.doc_a, b.doc_b) == ("alpha.md", "beta.md")
            assert b.title_a == "Alpha Cryostat" and b.title_b == "Beta Valve"
            assert b.pmi_score > 0.0
            assert len(b.seed_chunk_ids) == 2
            seed_rels = {idx.rel_path_at(pos) for cid in b.seed_chunk_ids if (pos := idx.pos_of(cid)) is not None}
            assert seed_rels == {"alpha.md", "beta.md"}

            assert find_pmi_citation_blindspots(empty_retrieval_index(), max_pairs=5) == ()
            with pytest.raises(YawRuntimeError) as exc_bad:
                find_pmi_citation_blindspots(idx, max_pairs=0)
            assert exc_bad.value.code == "INVALID_INPUT"

    asyncio.run(_run())


def test_find_pmi_citation_blindspots_dedups_titles_and_preserves_untitled(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path / "pmi_dedup", qa_model="")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)

    # Same normalized H1 title across dash/case/whitespace variants -> excluded
    (cfg.corpus_root / "dup_a.md").write_text(
        "# Orbital   Relay \u2014 Sector\nTelemetry calibrates plasma thruster nozzle.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "dup_b.md").write_text(
        "# orbital relay - sector\nBackup bay houses plasma thruster nozzle.\n", encoding="utf-8"
    )
    # Duplicate unordered title pair across distinct shards -> only highest-PMI pair kept
    (cfg.corpus_root / "shard_a1.md").write_text(
        "# Titan Reactor\nContains antimatter injector and positron manifold assembly.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "shard_b1.md").write_text(
        "# Europa Pump\nLinks antimatter injector and positron manifold assembly.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "shard_a2.md").write_text(
        "# Titan Reactor\nMentions muonicValve and sterile neutrino conduit.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "shard_b2.md").write_text(
        "# Europa Pump\nInspects sterile neutrino conduit timing.\n", encoding="utf-8"
    )
    # Untitled code files (empty doc_titles) -> must all be preserved and never collapsed together
    (cfg.corpus_root / "code_a1.py").write_text(
        "# quantum coupler init\ndef init_coupler(): return 1\n", encoding="utf-8"
    )
    (cfg.corpus_root / "code_b1.py").write_text(
        "# quantum coupler read\ndef read_coupler(): return 2\n", encoding="utf-8"
    )
    (cfg.corpus_root / "code_a2.py").write_text(
        "# magnetic nozzle align\ndef align_nozzle(): return 3\n", encoding="utf-8"
    )
    (cfg.corpus_root / "code_b2.py").write_text(
        "# magnetic nozzle check\ndef check_nozzle(): return 4\n", encoding="utf-8"
    )
    for idx in range(10):
        (cfg.corpus_root / f"bg_{idx}.md").write_text(
            f"# Archive {idx}\nGeology basalt limestone survey entry {idx}.\n", encoding="utf-8"
        )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            blindspots = find_pmi_citation_blindspots(get_retrieval_index(rt), max_pairs=10)
            pairs = {(b.doc_a, b.doc_b) for b in blindspots}
            assert ("dup_a.md", "dup_b.md") not in pairs
            assert ("shard_a1.md", "shard_b1.md") in pairs
            assert ("shard_a2.md", "shard_b2.md") not in pairs
            assert ("code_a1.py", "code_b1.py") in pairs
            assert ("code_a2.py", "code_b2.py") in pairs

    asyncio.run(_run())


def test_aconsolidate_graph_blindspots_bounds_tier0_and_reserved_capacity(tmp_path: Path) -> None:
    def _consolidate_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert len(cids) >= 2
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "cryo-manifold-bridge",
                        "pref_label": "Cryogenic Manifold Bridge",
                        "scope": "Connects cryogenic alpha and beta valve.",
                        "alt_labels": "cryo bridge, helium purge loop",
                        "kind": "synthesis",
                        "body": f"Connects [chunk_id={cids[0]}] and [chunk_id={cids[1]}].",
                    },
                }
            ],
        )

    srv, state = start_wire_replay_server(chat_responder=_consolidate_chat)
    try:
        # 1. Tier-0 (qa_model="") and wiki_root=None no-op safely on apply=True
        for name, extra in (("tier0", {"qa_model": "", "wiki_root": tmp_path / "tier0" / "wiki"}), ("nowiki", {})):
            ws = tmp_path / name
            cfg_noop = _cfg(ws, base_url=state["base_url"], corpus_root=ws / "corpus", **extra)
            if extra.get("wiki_root") is not None:
                Path(extra["wiki_root"]).mkdir(parents=True)
            assert cfg_noop.corpus_root is not None
            cfg_noop.corpus_root.mkdir(parents=True)
            (cfg_noop.corpus_root / "a.md").write_text("# Doc A\nCryogenic manifold purge alpha.\n", encoding="utf-8")
            (cfg_noop.corpus_root / "b.md").write_text("# Doc B\nCryogenic manifold valve beta.\n", encoding="utf-8")
            for idx in range(3):
                (cfg_noop.corpus_root / f"bg_{idx}.md").write_text(
                    f"# Archive {idx}\nGeology basalt survey {idx}.\n", encoding="utf-8"
                )

            async def _run_noop(c: Any = cfg_noop) -> None:
                async with runtime_lifespan(c, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
                    dry = await yaw_runtime.aconsolidate_graph_blindspots(rt, max_cards=5, apply=False)
                    assert len(dry["blindspots"]) == 1 and dry["queued"] == [] and dry["skipped"] == []
                    applied = await yaw_runtime.aconsolidate_graph_blindspots(rt, max_cards=5, apply=True)
                    assert applied["queued"] == [] and applied["skipped"] == ["a.md <-> b.md"]

            asyncio.run(_run_noop())

        # 2. Live Scout respects scout_queue_reserved and persists bridge card when slot is free
        ws_live = tmp_path / "live"
        cfg_live = _cfg(
            ws_live,
            base_url=state["base_url"],
            corpus_root=ws_live / "corpus",
            wiki_root=ws_live / "wiki",
        )
        assert cfg_live.corpus_root is not None and cfg_live.wiki_root is not None
        cfg_live.corpus_root.mkdir(parents=True)
        cfg_live.wiki_root.mkdir(parents=True)
        (cfg_live.corpus_root / "alpha.md").write_text(
            "# Alpha Cryostat\nCryogenic manifold feeds helium purge and cryogenic valve.\n", encoding="utf-8"
        )
        (cfg_live.corpus_root / "beta.md").write_text(
            "# Beta Valve\nCryogenic manifold connects exhaust tank and cryogenic valve.\n", encoding="utf-8"
        )
        (cfg_live.corpus_root / "alpha_alt.md").write_text(
            "# Alpha Cryostat\nSecondary bay routes baryon interferometer signal.\n", encoding="utf-8"
        )
        (cfg_live.corpus_root / "beta_alt.md").write_text(
            "# Beta Valve\nSecondary exhaust reads baryon interferometer signal.\n", encoding="utf-8"
        )
        for idx in range(5):
            (cfg_live.corpus_root / f"bg_{idx}.md").write_text(
                f"# Archive {idx}\nGeology basalt survey {idx}.\n", encoding="utf-8"
            )

        async def _run_live() -> None:
            async with runtime_lifespan(cfg_live, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                rt.scout_queue = asyncio.Queue(maxsize=1)
                if rt.scout_task is not None:
                    rt.scout_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await rt.scout_task
                assert rt.lm is not None
                rt.scout_task = asyncio.create_task(rt_scout.run_scout_worker(rt, rt.scout_queue, rt.lm))

                with rt.state_lock:
                    rt.scout_queue_reserved = 1
                blocked = await yaw_runtime.aconsolidate_graph_blindspots(rt, max_cards=5, apply=True)
                assert blocked["queued"] == [] and blocked["skipped"] == ["alpha.md <-> beta.md"]

                with rt.state_lock:
                    rt.scout_queue_reserved = 0
                queued = await yaw_runtime.aconsolidate_graph_blindspots(rt, max_cards=5, apply=True)
                assert queued["queued"] == ["alpha.md <-> beta.md"] and queued["skipped"] == []
                assert await wait_for_scout_idle(rt, timeout=15.0)
                assert any(e["slug"] == "cryo-manifold-bridge" for e in list_wiki_entries(rt))
                assert find_pmi_citation_blindspots(get_retrieval_index(rt), max_pairs=5) == ()
                dry_after = await yaw_runtime.aconsolidate_graph_blindspots(rt, max_cards=5, apply=False)
                assert dry_after["blindspots"] == []

        asyncio.run(_run_live())
    finally:
        srv.shutdown()
        srv.server_close()


def test_scout_skips_synthesis_on_concurrent_disk_drift_and_fails_on_non_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ws = tmp_path / "scout_synth_drift"
    cfg = replace(_cfg(ws), base_url="http://127.0.0.1:1/v1", wiki_root=ws / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    for idx in range(4):
        (cfg.corpus_root / f"doc_{idx}.md").write_text(
            f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
            encoding="utf-8",
        )
    lm = create_lm(cfg)
    runtime_logger = logging.getLogger("yaw.runtime")
    runtime_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="yaw.runtime")
    try:

        def _drift_during_scout(_q: Any, passages: Any, *_a: Any, **_kw: Any) -> Any:
            target_hp = passages[0]
            assert cfg.corpus_root is not None
            (cfg.corpus_root / target_hp.pointer.rel_posix_path).write_text(
                "# Apollo Note Drift\nEdited on disk while scout LLM synthesis ran.\n",
                encoding="utf-8",
            )
            hydrate_passage(target_hp.pointer, cfg.corpus_root, strict=True)
            return None

        monkeypatch.setattr(rt_scout, "synthesize_scout_card", _drift_during_scout)

        async def _verify_drift_skip() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert payload["card_queued"] is True
                assert await wait_for_scout_idle(rt, timeout=15.0) is True
                assert rt.lifecycle == "ready"
                assert rt.last_error is None

        asyncio.run(_verify_drift_skip())
        warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
        assert any("Skipping superseded scout synthesis after concurrent disk edit" in msg for msg in warnings)

        ws_err = tmp_path / "scout_non_drift"
        cfg_err = replace(_cfg(ws_err), base_url="http://127.0.0.1:1/v1", wiki_root=ws_err / "wiki")
        assert cfg_err.corpus_root is not None and cfg_err.wiki_root is not None
        cfg_err.corpus_root.mkdir(parents=True)
        cfg_err.wiki_root.mkdir(parents=True)
        for idx in range(4):
            (cfg_err.corpus_root / f"doc_{idx}.md").write_text(
                f"# Apollo Note {idx}\nApollo lunar telemetry record {idx} details booster state.\n",
                encoding="utf-8",
            )
        monkeypatch.setattr(
            rt_scout,
            "synthesize_scout_card",
            lambda *_a, **_kw: (_ for _ in ()).throw(YawRuntimeError("CONSISTENCY_ERROR", "Corrupt citation_graph")),
        )

        async def _verify_non_drift_fail() -> None:
            async with runtime_lifespan(cfg_err, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=lm) as rt:
                payload = await arecall_payload(rt, "Apollo lunar telemetry", top_k=1)
                assert payload["card_queued"] is True
                with pytest.raises(YawRuntimeError, match="Corrupt citation_graph"):
                    await wait_for_scout_idle(rt, timeout=10.0)
                assert rt.lifecycle == "error"
                assert rt.last_error is not None and "Corrupt citation_graph" in rt.last_error

        with pytest.raises(YawRuntimeError, match="Corrupt citation_graph"):
            asyncio.run(_verify_non_drift_fail())
    finally:
        runtime_logger.removeHandler(caplog.handler)
