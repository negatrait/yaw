"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
from numpy.typing import NDArray

import yaw.retrieval as yr
import yaw.runtime as yaw_runtime
import yaw.runtime.scout as rt_scout
import yaw.runtime.state as rt_state
from tests.runtime.runtime_helpers import (
    _assert_invalid_id_and_wiki_inputs,
    _cfg,
    seed_corpus_dir,
)
from tests.wire_replay import start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawRuntimeError, format_query_for_embedding
from yaw.pipeline import OpenAIBatchEmbedder
from yaw.qa import aask_runtime, make_qa_tools
from yaw.retrieval import (
    dump_recall_json,
    format_recall_text,
    hydrate_chunk_ids,
    open_readonly_db,
)
from yaw.runtime import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    aexpand_neighbors_payload,
    alexical_grep_payload,
    aread_chunk_payload,
    arecall_payload,
    call_on_loop,
    get_retrieval_index,
    list_wiki_entries,
    read_wiki_entry,
    recall_core_sync,
    reload_scout_predictor,
    resolve_scout_path,
    runtime_lifespan,
    wait_for_scout_idle,
    write_wiki_and_sync,
)
from yaw.wiki import create_lm, lint_wiki


def test_arecall_awaits_dspy_batch_embedder_acall_under_l3_semaphores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "doc.md").write_text("# Doc\nOrbital booster valve note.\n", encoding="utf-8")

        aclose_calls = 0

        async def _run() -> None:
            nonlocal aclose_calls
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=create_lm(cfg)) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)
                assert rt.embed_uses_async is True
                acall_calls: list[list[str]] = []
                orig_acall = rt.embed_fn.acall
                orig_aclose = rt.embed_fn.aclose

                async def _spy_acall(texts: list[str]) -> NDArray[np.float32]:
                    acall_calls.append(list(texts))
                    return await orig_acall(texts)

                async def _spy_aclose() -> None:
                    nonlocal aclose_calls
                    aclose_calls += 1
                    await orig_aclose()

                monkeypatch.setattr(rt.embed_fn, "acall", _spy_acall)
                monkeypatch.setattr(rt.embed_fn, "aclose", _spy_aclose)
                monkeypatch.setattr(
                    rt.embed_fn,
                    "__call__",
                    lambda _texts: pytest.fail("arecall_payload must not call sync __call__ on OpenAIBatchEmbedder"),
                )
                first_payload = await arecall_payload(rt, "orbital booster", top_k=1)
                assert len(first_payload["results"]) == 1
                payload = await arecall_payload(rt, "orbital booster", top_k=1)
                assert len(payload["results"]) == 1
                assert isinstance(payload["log_bf"], float) and isinstance(payload["coverage"], float)
                assert "certainty: log_bf=" in format_recall_text(payload)
                assert json.loads(dump_recall_json(payload)) == payload
                assert len(acall_calls) == 2

        asyncio.run(_run())
        assert aclose_calls >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_async_arecall_uses_single_acall_never_sync_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path / "recall_async"), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        for k in range(4):
            (cfg.corpus_root / f"stage_{k}.md").write_text(
                f"# Booster Stage {k}\n\n"
                f"Background telemetry overview for stage {k}.\n\n"
                f"Orbital booster valve specification record {k}.\n",
                encoding="utf-8",
            )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=create_lm(cfg)) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)
                acall_calls: list[list[str]] = []
                orig_acall = rt.embed_fn.acall

                async def _spy_acall(texts: list[str]) -> NDArray[np.float32]:
                    acall_calls.append(list(texts))
                    return await orig_acall(texts)

                monkeypatch.setattr(rt.embed_fn, "acall", _spy_acall)
                monkeypatch.setattr(
                    rt.embed_fn,
                    "__call__",
                    lambda _texts: pytest.fail("arecall_payload must not call sync __call__ on OpenAIBatchEmbedder"),
                )
                payload = await arecall_payload(rt, "orbital booster valve specification", top_k=3)
                assert len(payload["results"]) == 3
                assert len(acall_calls) == 1
                assert len(acall_calls[0]) == 1

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_tier0_zero_slm_mode_and_wiki_apis(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Booster\nOrbital booster valve calibration baseline.\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            assert rt.lm is None and rt.scout_queue is None
            res = await arecall_payload(rt, "orbital booster", top_k=2)
            assert len(res["results"]) >= 1 and "card_queued" not in res
            cid = int(res["results"][0]["chunk_id"])

            written = await write_wiki_and_sync(
                rt,
                slug="t0-note",
                title="Tier Zero Note",
                body="Synthesized orbital booster baseline citing [[alpha.md]].",
                source_chunk_ids=[cid],
            )
            assert written["changed"] is True and written["synced"] is True
            assert len(list_wiki_entries(rt)) == 1
            assert "Tier Zero Note" in read_wiki_entry(rt, "t0-note")
            assert (await aread_chunk_payload(rt, cid))["results"][0]["chunk_id"] == cid
            assert isinstance((await aexpand_neighbors_payload(rt, cid, top_k=4))["results"], list)
            assert lint_wiki(cfg).ok is True
            with pytest.raises(YawRuntimeError) as exc_once:
                await aask_runtime(rt, "Who?")
            assert exc_once.value.code == "MODEL_ERROR"

    asyncio.run(_run())


def test_positive_chunk_id_and_wiki_validation_precedence(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), qa_model="", wiki_root=tmp_path / "wiki")
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            rt.lifecycle = "starting"
            await _assert_invalid_id_and_wiki_inputs(rt)
            with pytest.raises(YawRuntimeError) as exc_nr_exp:
                await aexpand_neighbors_payload(rt, 1)
            assert exc_nr_exp.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_read:
                await aread_chunk_payload(rt, 1)
            assert exc_nr_read.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_wiki:
                await write_wiki_and_sync(rt, slug="card", title="Card", body="Body", source_chunk_ids=[1])
            assert exc_nr_wiki.value.code == "NOT_READY"
            with pytest.raises(YawRuntimeError) as exc_nr_rwiki:
                read_wiki_entry(rt, "card")
            assert exc_nr_rwiki.value.code == "NOT_READY"
            rt.lifecycle = "ready"

        assert rt.lifecycle == "stopped"
        await _assert_invalid_id_and_wiki_inputs(rt)
        with pytest.raises(YawRuntimeError) as exc_sd_exp:
            await aexpand_neighbors_payload(rt, 1)
        assert exc_sd_exp.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_read:
            await aread_chunk_payload(rt, 1)
        assert exc_sd_read.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_wiki:
            await write_wiki_and_sync(rt, slug="card", title="Card", body="Body", source_chunk_ids=[1])
        assert exc_sd_wiki.value.code == "SHUTTING_DOWN"
        with pytest.raises(YawRuntimeError) as exc_sd_rwiki:
            read_wiki_entry(rt, "card")
        assert exc_sd_rwiki.value.code == "SHUTTING_DOWN"

    asyncio.run(_run())


def test_aask_runtime_nowiki_errors_and_sparse_guards(tmp_path: Path) -> None:
    chat_mode = {"ungrounded": False}

    def _ask_chat(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "orbital", "top_k": 1}}])
        if chat_mode["ungrounded"]:
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"answer": "Bad secret-qa-tok [chunk_id=999999]"}}],
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        return 200, tool_reply(
            "Submit", [{"name": "submit", "args": {"answer": f"Orbital valve verified [chunk_id={cids[0]}]"}}]
        )

    srv, state = start_wire_replay_server(chat_responder=_ask_chat)
    try:
        cfg_no_wiki = replace(
            _cfg(tmp_path / "ask_nowiki", queue_maxsize=1, api_key="secret-qa-tok"),
            base_url=state["base_url"],
            wiki_root=None,
        )
        assert cfg_no_wiki.corpus_root is not None
        cfg_no_wiki.corpus_root.mkdir(parents=True)
        (cfg_no_wiki.corpus_root / "single.md").write_text(
            "# Single\nOrbital booster valve calibration specification.\n",
            encoding="utf-8",
        )

        async def _run_no_wiki() -> None:
            async with runtime_lifespan(
                cfg_no_wiki, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg_no_wiki)
            ) as rt:
                qa_res = await aask_runtime(rt, "What is calibrated?")
                assert qa_res.answer.startswith("Orbital valve verified")

                with pytest.raises(YawRuntimeError) as exc_blank:
                    await aask_runtime(rt, "   ")
                assert exc_blank.value.code == "INVALID_INPUT"

                chat_mode["ungrounded"] = True
                with pytest.raises(YawRuntimeError) as exc_mod:
                    await aask_runtime(rt, "Fail QA?")
                assert exc_mod.value.code == "MODEL_ERROR"

                grep_res = await alexical_grep_payload(rt, "calibration", top_k=5)
                assert len(grep_res["results"]) == 1
                rec_no_scout = await arecall_payload(rt, "orbital", top_k=1, allow_scout=False)
                assert "card_queued" not in rec_no_scout

                cid = int(rec_no_scout["results"][0]["chunk_id"])
                assert await aexpand_neighbors_payload(rt, cid, top_k=4) == {"results": []}
                with pytest.raises(YawRuntimeError) as exc_tk:
                    await aexpand_neighbors_payload(rt, cid, top_k=0)
                assert exc_tk.value.code == "INVALID_INPUT"
                with pytest.raises(YawRuntimeError) as exc_tk2:
                    await aexpand_neighbors_payload(rt, cid, top_k=MAX_RECALL_TOP_K + 1)
                assert exc_tk2.value.code == "INVALID_INPUT"

                assert list_wiki_entries(rt) == []
                with pytest.raises(YawRuntimeError) as exc_rw:
                    read_wiki_entry(rt, "note")
                assert exc_rw.value.code == "INVALID_INPUT"
                with pytest.raises(YawRuntimeError) as exc_ww:
                    await write_wiki_and_sync(rt, slug="note", title="Note", body="Body")
                assert exc_ww.value.code == "INVALID_INPUT"

        asyncio.run(_run_no_wiki())
    finally:
        srv.shutdown()
        srv.server_close()


def test_write_wiki_validation_dedup_timeout_and_stop_abort(tmp_path: Path) -> None:
    cfg_wiki = _cfg(tmp_path / "wiki_edges", wiki_root=tmp_path / "wiki_edges" / "wiki")
    assert cfg_wiki.corpus_root is not None and cfg_wiki.wiki_root is not None and cfg_wiki.db_path is not None
    cfg_wiki.corpus_root.mkdir(parents=True)
    cfg_wiki.wiki_root.mkdir(parents=True)
    (cfg_wiki.corpus_root / "alpha.md").write_text("# Alpha\nOrbital booster valve baseline.\n", encoding="utf-8")
    hold_wiki_embed = threading.Event()
    hold_wiki_embed.set()

    def wiki_gated_embed(texts: list[str]) -> NDArray[np.float32]:
        if any("HoldSyncCard" in t for t in texts):
            hold_wiki_embed.wait(timeout=5.0)
        return topic_embed(texts)

    async def _run_wiki_edges() -> None:
        async with runtime_lifespan(cfg_wiki, live=True, wait_for_ready=True, embed_fn=wiki_gated_embed, lm=None) as rt:
            cid = int((await arecall_payload(rt, "orbital", top_k=1))["results"][0]["chunk_id"])
            bad_wiki_cases: list[dict[str, Any]] = [
                {"slug": "s", "title": "### ", "body": "B"},
                {"slug": "s", "title": "T", "body": "B", "wait_for_sync": "yes"},
                {"slug": "s", "title": "T", "body": "B", "sync_timeout": float("nan")},
                {"slug": "s", "title": "T", "body": "B", "sync_timeout": -0.5},
                {"slug": "s", "title": "T", "body": "B", "source_chunk_ids": "123"},
                {"slug": "s", "title": "T", "body": "B", "source_chunk_ids": [999999]},
            ]
            for kwargs in bad_wiki_cases:
                with pytest.raises(YawRuntimeError) as exc_w:
                    await write_wiki_and_sync(rt, **kwargs)
                assert exc_w.value.code == "INVALID_INPUT"

            dedup_res = await write_wiki_and_sync(
                rt,
                slug="dedup-card",
                title="Dedup Card",
                body="Deduped source.",
                source_chunk_ids=[cid, cid],
                wait_for_sync=True,
                sync_timeout=0.0,
            )
            assert dedup_res["changed"] is True and dedup_res["synced"] is False

            hold_wiki_embed.clear()
            tmo_res = await write_wiki_and_sync(
                rt,
                slug="tmo-card",
                title="HoldSyncCard",
                body="HoldSyncCard timeout body.",
                wait_for_sync=True,
                sync_timeout=0.05,
            )
            assert tmo_res["synced"] is False and tmo_res["card_queued"] is True

            async def _stop_soon() -> None:
                await asyncio.sleep(0.05)
                rt.stop_event.set()
                for w in tuple(rt.reconcile_waiters):
                    w.set()

            stopper = asyncio.create_task(_stop_soon())
            stop_res = await write_wiki_and_sync(
                rt,
                slug="stop-card",
                title="HoldSyncCardStop",
                body="HoldSyncCard stop body.",
                wait_for_sync=True,
                sync_timeout=5.0,
            )
            await stopper
            assert stop_res["synced"] is False

    try:
        asyncio.run(_run_wiki_edges())
    finally:
        hold_wiki_embed.set()


def test_scout_worker_deactivation_and_error_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_wiki = _cfg(tmp_path / "scout_edges", wiki_root=tmp_path / "scout_edges" / "wiki")
    assert cfg_wiki.corpus_root is not None and cfg_wiki.wiki_root is not None and cfg_wiki.db_path is not None
    cfg_wiki.corpus_root.mkdir(parents=True)
    cfg_wiki.wiki_root.mkdir(parents=True)
    (cfg_wiki.corpus_root / "alpha.md").write_text("# Alpha\nOrbital booster valve baseline.\n", encoding="utf-8")

    async def _run_scout_edges() -> None:
        async with runtime_lifespan(
            cfg_wiki, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg_wiki)
        ) as rt:
            assert cfg_wiki.corpus_root is not None and cfg_wiki.db_path is not None and rt.lm is not None
            cid = int((await arecall_payload(rt, "orbital", top_k=1))["results"][0]["chunk_id"])
            hits = hydrate_chunk_ids(get_retrieval_index(rt), [(cid, 1.0)], cfg_wiki.corpus_root, conn=cfg_wiki.db_path)

            stale_passage = replace(hits[0], stale_on_disk=True)
            await rt_scout.process_scout_item(rt, ("q", (stale_passage,), (), rt.index_generation, None), rt.lm)

            rt.stop_event.set()
            await rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)

            rt.stop_event.clear()
            rt.lifecycle = "ready"
            _, lm_sem = rt_state.ensure_async_primitives(rt)
            await lm_sem.acquire()
            t_sem = asyncio.create_task(
                rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)
            )
            await asyncio.sleep(0.02)
            rt.lifecycle = "stopping"
            lm_sem.release()
            await t_sem

            rt.lifecycle = "ready"

            def _deactivating_scout(*_a: Any, **_kw: Any) -> tuple[str, str, str, str, tuple[int, ...]]:
                rt.lifecycle = "stopping"
                return ("x", "X", "Body", "note", (cid,))

            with monkeypatch.context() as mp:
                mp.setattr(rt_scout, "synthesize_scout_card", _deactivating_scout)
                await rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)

            rt.lifecycle = "ready"
            q_err: asyncio.Queue[yaw_runtime.ScoutQueueItem] = asyncio.Queue()
            await q_err.put(("q", hits, (), rt.index_generation, None))
            with monkeypatch.context() as mp:
                mp.setattr(
                    rt_scout,
                    "synthesize_scout_card",
                    lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("worker no cb")),
                )
                with pytest.raises(TypeError, match="worker no cb"):
                    await rt_scout.run_scout_worker(rt, q_err, rt.lm, on_error=None)
            assert rt.lifecycle == "error"
            assert rt.last_error is not None and "worker no cb" in rt.last_error

    asyncio.run(_run_scout_edges())


@pytest.mark.parametrize("queue_maxsize", [1, 2])
def test_gate_g1_concurrent_call_on_loop_and_aask_runtime_no_deadlock(tmp_path: Path, queue_maxsize: int) -> None:
    cfg_base = _cfg(tmp_path / f"g1_q{queue_maxsize}", queue_maxsize=queue_maxsize)
    assert cfg_base.corpus_root is not None
    cfg_base.corpus_root.mkdir(parents=True)
    (cfg_base.corpus_root / "alpha.md").write_text(
        "# Alpha Booster\nOrbital booster valve pressure limit is 42 bar.\n",
        encoding="utf-8",
    )
    (cfg_base.corpus_root / "beta.md").write_text(
        "# Beta Turbine\nSee Alpha Booster. Auxiliary turbine runs at 1800 rpm.\n",
        encoding="utf-8",
    )

    cid_re = re.compile(r"\[chunk_id=(\d+)\]")

    def _g1_chat(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        tool_count = sum(1 for m in msgs if m.get("role") == "tool")
        cids = [int(m) for m in cid_re.findall(json.dumps(msgs))]
        if tool_count == 0:
            return 200, tool_reply(
                "Search and grep",
                [
                    {"name": "search_passages", "args": {"query": "Orbital booster", "top_k": 2}},
                    {"name": "lexical_grep", "args": {"query": "turbine", "top_k": 2}},
                ],
            )
        if tool_count <= 2 and cids:
            return 200, tool_reply(
                "Expand and read",
                [
                    {"name": "expand_neighbors", "args": {"chunk_id": cids[0], "top_k": 2}},
                    {"name": "read_chunk", "args": {"chunk_id": cids[0]}},
                ],
            )
        return 200, tool_reply(
            "Submit",
            [{"name": "submit", "args": {"answer": f"42 bar [chunk_id={cids[0]}]"}}],
        )

    srv, state = start_wire_replay_server(chat_responder=_g1_chat)
    try:
        cfg = replace(cfg_base, base_url=state["base_url"])
        rt_holder: list[YawRuntime] = []

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=False, wait_for_ready=True, ready_timeout=None, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                rt_holder.append(rt)
                # Re-entrancy inside rt.async_loop thread must fail fast with CONSISTENCY_ERROR
                with pytest.raises(YawRuntimeError) as exc_reentrant:
                    call_on_loop(rt, arecall_payload(rt, "Orbital booster", top_k=1))
                assert exc_reentrant.value.code == "CONSISTENCY_ERROR"

                # Concurrent ThreadPoolExecutor(4) calling admitted QA tools + arecall_payload under queue_maxsize=1..2
                tools = make_qa_tools(rt, allow_scout=False, _admitted=True)

                def _worker(idx: int) -> str:
                    out = str(tools[idx % 2].func("Orbital booster" if idx % 2 == 0 else "turbine", top_k=2))
                    rec = call_on_loop(
                        rt, arecall_payload(rt, "Orbital booster", top_k=1, allow_scout=False, _admitted=True)
                    )
                    assert len(rec["results"]) == 1
                    return out

                def _run_pool() -> list[str]:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        return [f.result() for f in [pool.submit(_worker, i) for i in range(4)]]

                pool_outs = await asyncio.to_thread(_run_pool)
                assert all("[chunk_id=" in o for o in pool_outs)

                # Concurrent aask_runtime episodes under tight queue_maxsize=1..2 avoid deadlock or BUSY starvation
                qa_tasks = [asyncio.create_task(aask_runtime(rt, f"Question {i}?")) for i in range(queue_maxsize)]
                qa_results = await asyncio.gather(*qa_tasks)
                assert len(qa_results) == queue_maxsize
                assert all("42 bar" in r.answer for r in qa_results)

        asyncio.run(_run())
        # Closed/stopped loop rejects call_on_loop with NOT_READY
        with pytest.raises(YawRuntimeError) as exc_closed:
            call_on_loop(rt_holder[0], arecall_payload(rt_holder[0], "Orbital booster", top_k=1))
        assert exc_closed.value.code == "NOT_READY"
    finally:
        srv.shutdown()
        srv.server_close()


def test_gate_g2_skos_vocabulary_gap_citation_edge_and_pass2_lift(tmp_path: Path) -> None:
    g2_topics: tuple[tuple[str, ...], ...] = (
        ("prompt", "lengths", "requests", "variable"),
        ("continuous", "batching", "iteration", "scheduling"),
        ("unrelated", "archive", "telemetry", "mineral"),
        ("static", "padding", "uneven", "buffer"),
        ("glacier", "fjord"),
        ("cobalt", "quartz"),
        ("obsidian", "arctic"),
    )

    def g2_embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=64, topics=g2_topics, weight=3.0, noise_scale=0.0002)

    cid_re = re.compile(r"\[chunk_id=(\d+)\]\s+\(continuous_batching\.md:")

    def _g2_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs_json = json.dumps(req.get("messages", []))
        m = cid_re.search(msgs_json)
        assert m is not None, f"Expected continuous_batching.md chunk_id in scout prompt: {msgs_json}"
        cb_cid = int(m.group(1))
        fields = {
            "slug": "continuous-batching-uneven-prompts",
            "pref_label": "Continuous Batching for Uneven Prompt Lengths",
            "scope": "Iteration-level scheduling bridge for uneven decoder prompt lengths.",
            "alt_labels": "variable prompt length batching",
            "kind": "concept",
            "body": (
                "- Continuous batching handles uneven prompt lengths via iteration-level scheduling "
                f"[chunk_id={cb_cid}]."
            ),
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": fields}])

    srv, state = start_wire_replay_server(chat_responder=_g2_chat)
    try:
        cfg = replace(
            _cfg(tmp_path / "g2_skos"),
            base_url=state["base_url"],
            wiki_root=tmp_path / "g2_skos" / "wiki",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)

        # Target corpus doc omits "uneven", "prompt", "lengths", and "requests" completely
        (cfg.corpus_root / "continuous_batching.md").write_text(
            "# Continuous Batching\n"
            "Iteration-level scheduling packs incoming decoder items into active slots without fixed barriers.\n",
            encoding="utf-8",
        )
        # 9 distractors share "uneven" (df=9 > d_query=8) with balanced topics so p1_rank > 1 deterministically
        ortho = ("glacier fjord", "cobalt quartz", "obsidian arctic")
        for i in range(9):
            (cfg.corpus_root / f"distractor_{i}.md").write_text(
                f"# Static Padding Notes {i}\n"
                f"Uneven variable buffer padding wastes static slot capacity {ortho[i % 3]} {i}.\n",
                encoding="utf-8",
            )
        for i in range(6):
            (cfg.corpus_root / f"distractor_{9 + i}.md").write_text(
                f"# Archive Record {9 + i}\nUnrelated archive telemetry mineral log {9 + i}.\n",
                encoding="utf-8",
            )

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=g2_embed, lm=create_lm(cfg)
            ) as rt:
                # Reload scout predictor cleanly (uncompiled -> ReAct still carries all 4 tools in instructions)
                assert resolve_scout_path(cfg) is None
                assert rt.scout_predictor is None
                reloaded = reload_scout_predictor(rt)
                assert isinstance(reloaded, dspy.ReAct)
                assert reloaded.react.signature is not None
                for tool_name in ("search_passages", "lexical_grep", "expand_neighbors", "read_chunk"):
                    assert tool_name in reloaded.react.signature.instructions

                # Pass-1: vocabulary-gap query has weak certainty (coverage < 0.5) and ranks continuous_batching.md > 1
                p1 = await arecall_payload(rt, "uneven prompt lengths", top_k=3)
                assert p1.get("card_queued") is True
                p1_corpus = [
                    r["source"]["rel_posix_path"]
                    for r in p1["results"]
                    if not str(r["source"]["rel_posix_path"]).startswith("wiki:")
                ]
                p1_rank = (
                    p1_corpus.index("continuous_batching.md") + 1
                    if "continuous_batching.md" in p1_corpus
                    else len(p1_corpus) + 1
                )
                assert p1_rank > 1, f"Expected Pass-1 vocabulary gap rank > 1, got {p1_corpus}"

                # Drain scout + await live CocoIndex watch & citation_graph rebuild
                assert await wait_for_scout_idle(rt, timeout=30.0) is True
                assert lint_wiki(cfg).ok is True

                # Verify SKOS card content and real citation_graph edge wiki: -> continuous_batching.md
                card_text = read_wiki_entry(rt, "continuous-batching-uneven-prompts")
                assert "## Facts\n" in card_text
                assert "## Aliases\n" in card_text
                assert "## Sources\n[1]: continuous_batching.md#L1-L2" in card_text

                idx = get_retrieval_index(rt)
                wiki_rel = "wiki:continuous-batching-uneven-prompts.md"
                assert wiki_rel in idx.distinct_paths
                wiki_di = idx.distinct_paths.index(wiki_rel)
                cb_di = idx.distinct_paths.index("continuous_batching.md")
                assert idx.citation_graph is not None
                cg = idx.citation_graph
                wiki_positions = np.flatnonzero(idx.path_idx == wiki_di).tolist()
                targets = [dst for pos in wiki_positions for dst in cg.fx[cg.fi[pos] : cg.fi[pos + 1]].tolist()]
                assert cb_di in targets, f"Expected citation_graph edge {wiki_rel} -> continuous_batching.md"

                # Pass-2: same query lifts ground-truth corpus doc strictly higher via SKOS bridge + citation diffusion
                p2 = await arecall_payload(rt, "uneven prompt lengths", top_k=3)
                p2_corpus = [
                    r["source"]["rel_posix_path"]
                    for r in p2["results"]
                    if not str(r["source"]["rel_posix_path"]).startswith("wiki:")
                ]
                assert "continuous_batching.md" in p2_corpus
                p2_rank = p2_corpus.index("continuous_batching.md") + 1
                assert p2_rank < p1_rank, f"Expected Pass-2 rank lift ({p1_rank} -> {p2_rank}), got {p2_corpus}"
                assert p2_rank == 1

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def _seed_raw_root_ws(root: Path, *, base_url: str | None = None, qa_model: str = "") -> tuple[Any, Path]:
    from yaw.wiki import write_raw_note

    raw_dir = root / ".yaw" / "raw"
    wiki_dir = root / "wiki"
    cfg = replace(
        _cfg(root),
        base_url=base_url if base_url is not None else "http://127.0.0.1:1/v1",
        qa_model=qa_model,
        wiki_root=wiki_dir,
        raw_root=raw_dir,
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    assert yaw_runtime.resolve_raw_root(cfg) == raw_dir
    raw_path, changed = write_raw_note(
        raw_dir,
        "preseed/session-a",
        "Session Alpha",
        "Helium thruster cryo valve operates at 1.9 Kelvin.",
        kind="session",
    )
    assert changed is True and raw_path.is_file()
    return cfg, raw_path


def test_raw_root_empty_corpus_recall_qa_write_raw_and_wiki_provenance(tmp_path: Path) -> None:
    def _qa_raw_chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = req.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "cryo valve 1.9 Kelvin"}}])
        joined = json.dumps(msgs)
        m = re.search(r"\[chunk_id=(\d+)\]\s+\(raw:preseed/session-a\.md:", joined)
        assert m is not None, f"Expected raw:preseed/session-a.md in tool output: {joined}"
        cid = int(m.group(1))
        return 200, tool_reply(
            "Submit",
            [{"name": "submit", "args": {"answer": f"It operates at 1.9 Kelvin [chunk_id={cid}]."}}],
        )

    srv, state = start_wire_replay_server(chat_responder=_qa_raw_chat)
    try:
        cfg, _ = _seed_raw_root_ws(tmp_path / "raw_ws", base_url=state["base_url"], qa_model="openai/mock-qa")

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=True, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg), enable_scout=False
            ) as rt:
                assert rt.lifecycle == "ready"
                assert get_retrieval_index(rt).size >= 1

                rec = await arecall_payload(rt, "cryo valve 1.9 Kelvin", top_k=3)
                raw_hits = [r for r in rec["results"] if r["source"]["rel_posix_path"] == "raw:preseed/session-a.md"]
                assert raw_hits and "1.9 Kelvin" in raw_hits[0]["text"]
                assert "stale" not in raw_hits[0]
                raw_cid = int(raw_hits[0]["chunk_id"])

                read_raw = await aread_chunk_payload(rt, raw_cid)
                assert "1.9 Kelvin" in read_raw["results"][0]["text"]
                grep_raw = await alexical_grep_payload(rt, "Kelvin", top_k=2)
                assert any(r["chunk_id"] == raw_cid for r in grep_raw["results"])

                qa_res = await aask_runtime(rt, "What temperature does the helium thruster cryo valve operate at?")
                assert "1.9 Kelvin" in qa_res.answer
                assert qa_res.passages and qa_res.passages[0].pointer.rel_posix_path == "raw:preseed/session-a.md"
                assert qa_res.citations and "raw:preseed/session-a.md" in qa_res.citations[0]

                bad_wait_flag: Any = "yes"
                with pytest.raises(YawRuntimeError) as exc_bad_raw:
                    await yaw_runtime.write_raw_and_sync(
                        rt, slug="bad-raw", title="T", body="B", wait_for_sync=bad_wait_flag
                    )
                assert exc_bad_raw.value.code == "INVALID_INPUT"

                live_raw = await yaw_runtime.write_raw_and_sync(
                    rt,
                    slug="live/session-b",
                    title="Session Beta",
                    body="Orbital booster gimbal telemetry note.",
                    kind="session",
                    wait_for_sync=True,
                )
                assert live_raw["changed"] is True and live_raw["synced"] is True
                assert live_raw["card_queued"] is False
                assert live_raw["rel_path"] == "raw:live/session-b.md"
                assert "raw:live/session-b.md" in get_retrieval_index(rt).doc_titles

                tmo_raw = await yaw_runtime.write_raw_and_sync(
                    rt,
                    slug="live/session-timeout",
                    title="Session Timeout",
                    body="Timeout check note.",
                    wait_for_sync=True,
                    sync_timeout=0.0,
                )
                assert tmo_raw["changed"] is True and tmo_raw["synced"] is False and tmo_raw["card_queued"] is True

                synth = await write_wiki_and_sync(
                    rt,
                    slug="synth-cryo",
                    title="Synth Cryo",
                    body=f"Synthesized cryo summary [chunk_id={raw_cid}].",
                    source_chunk_ids=[raw_cid],
                    wait_for_sync=True,
                )
                assert synth["changed"] is True and synth["synced"] is True
                assert lint_wiki(cfg).ok is True

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_make_runtime_tools_title_prefixing_and_arg_descriptions(tmp_path: Path) -> None:
    cfg, _ = _seed_raw_root_ws(tmp_path / "raw_tools")

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None, enable_scout=False
        ) as rt:
            rec = await arecall_payload(rt, "cryo valve 1.9 Kelvin", top_k=3)
            raw_cid = int(rec["results"][0]["chunk_id"])

            rt_tools = yaw_runtime.make_runtime_tools(rt, allow_scout=False)
            assert [getattr(fn, "__name__", "") for fn in rt_tools] == [
                "search_passages",
                "lexical_grep",
                "expand_neighbors",
                "read_chunk",
            ]
            s_out = await asyncio.to_thread(rt_tools[0], "cryo valve 1.9 Kelvin")
            assert "raw:preseed/session-a.md" in s_out and "[STALE ON DISK]" not in s_out
            assert "Title: Session Alpha" not in s_out

            titled_tools = yaw_runtime.make_runtime_tools(rt, allow_scout=False, include_title=True)
            titled_out = await asyncio.to_thread(titled_tools[0], "cryo valve 1.9 Kelvin")
            assert "Title: Session Alpha\n" in titled_out
            titled_read = await asyncio.to_thread(titled_tools[3], raw_cid)
            assert "Title: Session Alpha\n" in titled_read
            assert format_recall_text(rec, include_title=True).count("Title: Session Alpha\n") == 1

            prefixed_payload = {
                "results": [
                    {
                        "chunk_id": raw_cid,
                        "score": 1.0,
                        "text": "Title: Session Alpha\nBody line.",
                        "source": {
                            "rel_posix_path": "raw:preseed/session-a.md",
                            "start_line": 1,
                            "end_line": 2,
                            "title": "Session Alpha",
                        },
                    }
                ]
            }
            assert format_recall_text(prefixed_payload, include_title=True).count("Title: Session Alpha") == 1

            assert yaw_runtime.RUNTIME_TOOL_ARG_DESCS is rt_state.RUNTIME_TOOL_ARG_DESCS
            scout_dspy_tools, _ = rt_scout._build_scout_dspy_tools_and_predictor(rt, None)
            assert len(scout_dspy_tools) == 4
            for tool_obj, expected_desc in zip(scout_dspy_tools, yaw_runtime.RUNTIME_TOOL_ARG_DESCS, strict=True):
                assert tool_obj.arg_desc == expected_desc
            assert await wait_for_scout_idle(rt, timeout=None) is True

    asyncio.run(_run())


def test_raw_root_offline_drift_marks_dependent_wiki_stale_and_blocks_cite(tmp_path: Path) -> None:
    cfg, raw_path = _seed_raw_root_ws(tmp_path / "raw_drift")

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None, enable_scout=False
        ) as rt:
            rec = await arecall_payload(rt, "cryo valve 1.9 Kelvin", top_k=3)
            raw_cid = int(rec["results"][0]["chunk_id"])
            synth = await write_wiki_and_sync(
                rt,
                slug="synth-cryo",
                title="Synth Cryo",
                body=f"Synthesized cryo summary [chunk_id={raw_cid}].",
                source_chunk_ids=[raw_cid],
                wait_for_sync=True,
            )
            assert synth["changed"] is True and synth["synced"] is True
            assert lint_wiki(cfg).ok is True

            raw_path.write_text("# Session Alpha\nMutated offline without reindexing.\n", encoding="utf-8")
            drifted = await arecall_payload(rt, "cryo valve", top_k=5)
            by_rel = {r["source"]["rel_posix_path"]: r for r in drifted["results"]}
            assert by_rel["raw:preseed/session-a.md"].get("stale") is True
            assert by_rel["raw:preseed/session-a.md"]["text"] == ""
            assert by_rel["wiki:synth-cryo.md"].get("stale") is True
            assert by_rel["wiki:synth-cryo.md"]["text"] == ""
            assert lint_wiki(cfg).ok is False

            with pytest.raises(YawRuntimeError) as exc_stale_raw:
                await write_wiki_and_sync(
                    rt,
                    slug="stale-raw-ref",
                    title="Stale Raw Ref",
                    body="Should fail.",
                    source_chunk_ids=[raw_cid],
                )
            assert exc_stale_raw.value.code == "CONSISTENCY_ERROR"

    asyncio.run(_run())


def test_single_http_recall_and_fast_flag_preserves_hydration_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.runtime.recall_ops as yr_recall

    cfg = seed_corpus_dir(
        tmp_path,
        {
            "a.md": "# Doc A\nOrbital booster valve pressure log. Secondary telemetry reading confirms stability.\n",
            "b.md": "# Doc B\nOrbital booster cryogenic nozzle spec. Secondary helium purge check.\n",
        },
        wiki_root_enabled=False,
    )
    embed_calls: list[list[str]] = []

    def _counting_embed(texts: list[str]) -> NDArray[np.float32]:
        embed_calls.append(list(texts))
        return topic_embed(texts)

    hydrate_calls = 0
    orig_hydrate = yr_recall.hydrate_result_passages

    def _counting_hydrate(*args: Any, **kwargs: Any) -> Any:
        nonlocal hydrate_calls
        hydrate_calls += 1
        return orig_hydrate(*args, **kwargs)

    monkeypatch.setattr(yr_recall, "hydrate_result_passages", _counting_hydrate)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=_counting_embed, lm=None) as rt:
            embed_calls.clear()
            hyd_before = hydrate_calls
            p_fast = await arecall_payload(rt, "Orbital booster valve", top_k=2, allow_scout=True, fast=True)
            assert 1 <= len(p_fast["results"]) <= 2
            assert len(embed_calls) == 1
            assert hydrate_calls - hyd_before == 1
            assert not p_fast.get("card_queued", False)

            embed_calls.clear()
            hyd_before_std = hydrate_calls
            p_std = await arecall_payload(rt, "Orbital booster valve", top_k=2, allow_scout=False, fast=False)
            assert 1 <= len(p_std["results"]) <= 2
            assert len(embed_calls) == 1
            assert hydrate_calls - hyd_before_std == 1

    asyncio.run(_run())


def test_make_runtime_tools_search_skips_call_on_loop_and_shares_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path / "sync_tools", queue_maxsize=2), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha.md").write_text(
            "# Alpha Booster\nOrbital booster valve pressure limit is 42 bar.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta.md").write_text(
            "# Beta Turbine\nOrbital booster auxiliary turbine specification.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=create_lm(cfg)) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)

                def _forbid_call_on_loop(*_a: Any, **_kw: Any) -> Any:
                    raise AssertionError("make_runtime_tools search_passages must never call call_on_loop")

                monkeypatch.setattr(rt_state, "call_on_loop", _forbid_call_on_loop)
                monkeypatch.setattr(yaw_runtime, "call_on_loop", _forbid_call_on_loop)
                monkeypatch.setattr(
                    rt.embed_fn,
                    "acall",
                    lambda _texts: pytest.fail("sync search_passages must not call OpenAIBatchEmbedder.acall"),
                )

                search_passages, _, _, _ = yaw_runtime.make_runtime_tools(rt, allow_scout=False)
                out = await asyncio.to_thread(search_passages, "Orbital booster", 2)
                assert "[chunk_id=" in out
                assert "alpha.md" in out

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_recall_payload_sync_shares_admission_and_matches_arecall_payload(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "shared_admit", queue_maxsize=2)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text(
        "# Doc A\nOrbital booster valve pressure limit is 42 bar.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "b.md").write_text(
        "# Doc B\nOrbital booster cryogenic purge valve calibration.\n", encoding="utf-8"
    )

    entered_async = threading.Event()
    entered_sync = threading.Event()
    release_all = threading.Event()
    gate_active = threading.Event()

    def gated_embed(texts: list[str]) -> NDArray[np.float32]:
        if gate_active.is_set():
            if any("hold-async" in t for t in texts):
                entered_async.set()
                assert release_all.wait(timeout=5.0)
            elif any("hold-sync" in t for t in texts):
                entered_sync.set()
                assert release_all.wait(timeout=5.0)
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=gated_embed, lm=None) as rt:
            async_p = await arecall_payload(rt, "orbital booster valve", top_k=2, allow_scout=False)
            sync_p = yaw_runtime.recall_payload_sync(rt, "orbital booster valve", top_k=2, allow_scout=False)
            assert sync_p == async_p

            gate_active.set()
            t_async = asyncio.create_task(arecall_payload(rt, "hold-async", top_k=1, allow_scout=False))
            t_sync = asyncio.create_task(
                asyncio.to_thread(yaw_runtime.recall_payload_sync, rt, "hold-sync", top_k=1, allow_scout=False)
            )
            try:
                assert await asyncio.to_thread(entered_async.wait, 5.0)
                assert await asyncio.to_thread(entered_sync.wait, 5.0)
                assert rt.active_queries == 2

                with pytest.raises(YawRuntimeError) as exc_async_busy:
                    await arecall_payload(rt, "overflow async", top_k=1)
                assert exc_async_busy.value.code == "BUSY"

                with pytest.raises(YawRuntimeError) as exc_sync_busy:
                    await asyncio.to_thread(yaw_runtime.recall_payload_sync, rt, "overflow sync", top_k=1)
                assert exc_sync_busy.value.code == "BUSY"
            finally:
                release_all.set()
                await t_async
                await t_sync
            assert rt.active_queries == 0

    try:
        asyncio.run(_run())
    finally:
        release_all.set()


def test_recall_payload_sync_off_loop_full_scout_queue_returns_card_queued_false(
    ro_apollo_rt: tuple[asyncio.Runner, YawRuntime],
) -> None:
    runner, rt = ro_apollo_rt

    async def _run() -> None:
        rt.scout_queue = asyncio.Queue(maxsize=1)
        p1 = await asyncio.to_thread(
            yaw_runtime.recall_payload_sync, rt, "unrelated first probe", top_k=1, allow_scout=True
        )
        assert p1.get("card_queued") is True
        p2 = await asyncio.to_thread(
            yaw_runtime.recall_payload_sync, rt, "unrelated second probe", top_k=1, allow_scout=True
        )
        assert p2.get("card_queued") is not True
        with rt.state_lock:
            assert "unrelated second probe" not in rt.scout_seen_queries
        assert rt.scout_queue.qsize() == 1

    runner.run(_run())


def test_stage5_runtime_explicit_top_k_hydrates_k_passages_vs_adaptive_none(tmp_path: Path) -> None:
    import functools

    topics = (("orbital", "booster", "valve"), *[(f"bg{k}",) for k in range(10)])
    cfg = replace(
        _cfg(tmp_path / "stage5_runtime", queue_maxsize=2), chunk_size=300, chunk_overlap=0, min_chunk_size=10
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(2):
        (cfg.corpus_root / f"anchor_{i}.md").write_text(
            f"# Anchor {i}\nOrbital booster valve pressure calibration {i}.\n", encoding="utf-8"
        )
    for k in range(10):
        (cfg.corpus_root / f"tail_{k:02d}.md").write_text(
            f"# Tail {k:02d}\nbg{k} orbital telemetry log entry {k}.\n", encoding="utf-8"
        )
    emb = functools.partial(topic_embed, dim=32, topics=topics, weight=4.0, noise_scale=0.002)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=emb, lm=None, enable_scout=False
        ) as rt:
            p_none = yaw_runtime.recall_payload_sync(rt, "orbital booster valve", top_k=None, allow_scout=False)
            none_cids = [int(r["chunk_id"]) for r in p_none["results"]]
            assert 1 <= len(none_cids) < 7

            p_k7 = yaw_runtime.recall_payload_sync(rt, "orbital booster valve", top_k=7, allow_scout=False)
            k7_cids = [int(r["chunk_id"]) for r in p_k7["results"]]
            k7_paths = [r["source"]["rel_posix_path"] for r in p_k7["results"]]
            k7_next_cids = [int(n["chunk_id"]) for n in p_k7.get("next", ())]
            assert len(k7_cids) == 7
            assert len(set(k7_paths)) == 7
            assert k7_cids[: len(none_cids)] == none_cids
            assert len(k7_next_cids) == 3
            assert set(k7_cids).isdisjoint(k7_next_cids)

            p_k1 = yaw_runtime.recall_payload_sync(rt, "orbital booster valve", top_k=1, allow_scout=False)
            k1_cids = [int(r["chunk_id"]) for r in p_k1["results"]]
            k1_next_cids = [int(n["chunk_id"]) for n in p_k1.get("next", ())]
            assert k1_cids == [none_cids[0]]
            assert len(k1_next_cids) == 3
            assert set(k1_cids).isdisjoint(k1_next_cids)

            p_cap = yaw_runtime.recall_payload_sync(
                rt, "orbital booster valve", top_k=MAX_RECALL_TOP_K, allow_scout=False
            )
            assert 7 <= len(p_cap["results"]) <= min(12, MAX_RECALL_TOP_K)

    asyncio.run(_run())


def test_stage5_runtime_top_k17_skips_duplicate_island_tail_chunks(tmp_path: Path) -> None:
    import functools

    topics = (("orbital", "booster", "valve"), *[(f"bg{k}",) for k in range(20)])
    cfg = replace(
        _cfg(tmp_path / "stage5_runtime_k17", queue_maxsize=2), chunk_size=120, chunk_overlap=0, min_chunk_size=10
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(2):
        (cfg.corpus_root / f"anchor_{i}.md").write_text(
            f"# Anchor {i}\nOrbital booster valve pressure calibration {i}.\n", encoding="utf-8"
        )
    for k in range(8):
        (cfg.corpus_root / f"multi_{k:02d}.md").write_text(
            f"# Multi Tail {k:02d}\n"
            f"bg{k} orbital booster telemetry paragraph alpha record number {k:02d} calibration.\n\n"
            f"bg{k} orbital booster telemetry paragraph beta record number {k:02d} verification.\n\n"
            f"bg{k} orbital booster telemetry paragraph gamma record number {k:02d} archive.\n",
            encoding="utf-8",
        )
    for k in range(8, 20):
        (cfg.corpus_root / f"single_{k:02d}.md").write_text(
            f"# Single Tail {k:02d}\nbg{k} telemetry log entry {k:02d}.\n", encoding="utf-8"
        )
    emb = functools.partial(topic_embed, dim=32, topics=topics, weight=4.0, noise_scale=0.002)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=emb, lm=None, enable_scout=False
        ) as rt:
            assert cfg.db_path is not None
            with open_readonly_db(cfg.db_path) as ro:
                multi_island_counts = ro.execute(
                    "SELECT COUNT(*) FROM ("
                    "  SELECT rel_path, ast_island_start, ast_island_end FROM chunks "
                    "  GROUP BY rel_path, ast_island_start, ast_island_end HAVING COUNT(*) >= 2"
                    ")"
                ).fetchone()[0]
            assert multi_island_counts >= 8

            p_k17 = yaw_runtime.recall_payload_sync(rt, "orbital booster valve", top_k=17, allow_scout=False)
            top_cids = [int(r["chunk_id"]) for r in p_k17["results"]]
            top_islands = {
                (r["source"]["rel_posix_path"], int(r["source"]["start_line"]), int(r["source"]["end_line"]))
                for r in p_k17["results"]
            }
            next_cids = [int(n["chunk_id"]) for n in p_k17.get("next", ())]
            assert len(top_cids) == 17
            assert len(top_islands) == 17
            assert len(next_cids) == 3
            assert set(top_cids).isdisjoint(next_cids)
            with open_readonly_db(cfg.db_path) as ro:
                all_cids = [*top_cids, *next_cids]
                placeholders = ",".join("?" for _ in all_cids)
                cid_islands = {
                    int(cid): (str(rp), int(is_), int(ie_))
                    for cid, rp, is_, ie_ in ro.execute(
                        "SELECT chunk_id, rel_path, ast_island_start, ast_island_end "
                        f"FROM chunks WHERE chunk_id IN ({placeholders})",
                        all_cids,
                    ).fetchall()
                }
            assert len({cid_islands[c] for c in top_cids}) == 17
            assert {cid_islands[c] for c in top_cids}.isdisjoint(cid_islands[c] for c in next_cids)

    asyncio.run(_run())


def test_stage5b_arecall_midflight_overlap_parity_staleness_and_error_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.retrieval as yr

    topics = (("orbital", "booster", "valve"), ("helium", "cryo"), ("basalt", "mineral"))
    srv, state = start_wire_replay_server(
        embed_dim=16,
        embed_vec_fn=lambda text: topic_embed([text], dim=16, topics=topics)[0],
    )
    try:
        cfg = replace(
            _cfg(tmp_path / "stage5b_runtime", queue_maxsize=2),
            base_url=state["base_url"],
            chunk_size=300,
            chunk_overlap=0,
            min_chunk_size=10,
        )
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha.md").write_text(
            "# Alpha Valve\nOrbital booster valve pressure limit is 42 bar.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta.md").write_text(
            "# Beta Cryo\nSee Alpha Valve. Helium cryo purge feeds the orbital booster.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "gamma.md").write_text(
            "# Gamma Log\nBasalt mineral sample log without target terms.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=None, enable_scout=False) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)
                orig_acall = rt.embed_fn.acall
                orig_prep = yr.prepare_stage1_lex
                orig_search = yr.search_index

                # (a) Concurrent prep inside 45 ms embed window + tx release + parity with recall_payload_sync
                prep_done = threading.Event()
                prep_tx_states: list[bool] = []
                prep_used_in_search: list[Any] = []

                def _spy_prep(conn: Any, *args: Any, **kwargs: Any) -> Any:
                    try:
                        res = orig_prep(conn, *args, **kwargs)
                        prep_tx_states.append(bool(conn.in_transaction))
                        return res
                    finally:
                        prep_done.set()

                def _spy_search(*args: Any, **kwargs: Any) -> Any:
                    prep_used_in_search.append(kwargs.get("lex_prep"))
                    return orig_search(*args, **kwargs)

                async def _delayed_acall(texts: list[str]) -> NDArray[np.float32]:
                    await asyncio.sleep(0.045)
                    assert await asyncio.to_thread(prep_done.wait, 2.0)
                    return await orig_acall(texts)

                query_a = "Alpha Valve orbital booster basalt quasarzx"
                sync_ref = await asyncio.to_thread(
                    yaw_runtime.recall_payload_sync, rt, query_a, top_k=2, allow_scout=False
                )
                with monkeypatch.context() as mp:
                    mp.setattr(yr, "prepare_stage1_lex", _spy_prep)
                    mp.setattr(yr, "search_index", _spy_search)
                    mp.setattr(rt.embed_fn, "acall", _delayed_acall)
                    async_res = await arecall_payload(rt, query_a, top_k=2, allow_scout=False)

                assert prep_tx_states == [False]
                assert len(prep_used_in_search) == 1 and prep_used_in_search[0] is not None
                for key in (
                    "results",
                    "next",
                    "links",
                    "log_bf",
                    "coverage",
                    "uncovered_terms",
                    "absent_terms",
                    "query_gaps",
                ):
                    assert async_res.get(key) == sync_ref.get(key)

                # (b) Midflight index_generation bump discards stale Stage1LexPrep safely
                prep_done_b = threading.Event()
                search_preps_b: list[Any] = []

                def _spy_prep_b(conn: Any, *args: Any, **kwargs: Any) -> Any:
                    try:
                        return orig_prep(conn, *args, **kwargs)
                    finally:
                        prep_done_b.set()

                def _spy_search_b(*args: Any, **kwargs: Any) -> Any:
                    search_preps_b.append(kwargs.get("lex_prep"))
                    return orig_search(*args, **kwargs)

                async def _reindexing_acall(texts: list[str]) -> NDArray[np.float32]:
                    await asyncio.sleep(0.045)
                    assert await asyncio.to_thread(prep_done_b.wait, 2.0)
                    with rt.index_lock:
                        rt.index_generation += 1
                    return await orig_acall(texts)

                with monkeypatch.context() as mp:
                    mp.setattr(yr, "prepare_stage1_lex", _spy_prep_b)
                    mp.setattr(yr, "search_index", _spy_search_b)
                    mp.setattr(rt.embed_fn, "acall", _reindexing_acall)
                    stale_safe = await arecall_payload(rt, query_a, top_k=2, allow_scout=False)

                assert search_preps_b == [None]
                assert stale_safe["results"] == sync_ref["results"]

                # (c) Error in aembed_texts propagates only AFTER prep thread finishes
                prep_entered_c = threading.Event()
                prep_release_c = threading.Event()
                prep_exited_c = threading.Event()

                def _slow_prep_c(conn: Any, *args: Any, **kwargs: Any) -> Any:
                    prep_entered_c.set()
                    assert prep_release_c.wait(timeout=2.0)
                    try:
                        return orig_prep(conn, *args, **kwargs)
                    finally:
                        prep_exited_c.set()

                async def _failing_acall(_texts: list[str]) -> NDArray[np.float32]:
                    assert await asyncio.to_thread(prep_entered_c.wait, 2.0)
                    # Release prep slightly later so failing_acall exits first if gather doesn't wait
                    asyncio.get_running_loop().call_later(0.05, prep_release_c.set)
                    raise YawRuntimeError("MODEL_ERROR", "midflight embed boom")

                with monkeypatch.context() as mp:
                    mp.setattr(yr, "prepare_stage1_lex", _slow_prep_c)
                    mp.setattr(rt.embed_fn, "acall", _failing_acall)
                    with pytest.raises(YawRuntimeError) as exc_c:
                        await arecall_payload(rt, query_a, top_k=2, allow_scout=False)
                assert exc_c.value.code == "MODEL_ERROR"
                assert prep_exited_c.is_set() is True

                # (d) Outer CancelledError drains midflight _prepare_stage1_lex_thread before admit_runtime_read exits
                prep_entered_d = threading.Event()
                prep_release_d = threading.Event()
                prep_exited_d = threading.Event()

                def _gated_prep_d(conn: Any, *args: Any, **kwargs: Any) -> Any:
                    prep_entered_d.set()
                    assert prep_release_d.wait(timeout=5.0)
                    try:
                        return orig_prep(conn, *args, **kwargs)
                    finally:
                        prep_exited_d.set()

                async def _slow_acall_d(texts: list[str]) -> NDArray[np.float32]:
                    await asyncio.sleep(5.0)
                    return await orig_acall(texts)

                with monkeypatch.context() as mp:
                    mp.setattr(yr, "prepare_stage1_lex", _gated_prep_d)
                    mp.setattr(rt.embed_fn, "acall", _slow_acall_d)
                    recall_task = asyncio.create_task(arecall_payload(rt, query_a, top_k=2, allow_scout=False))
                    assert await asyncio.to_thread(prep_entered_d.wait, 2.0)
                    assert rt.active_queries == 1
                    assert recall_task.cancel() is True
                    await asyncio.sleep(0.03)
                    assert recall_task.done() is False
                    assert rt.active_queries == 1
                    assert prep_exited_d.is_set() is False
                    prep_release_d.set()
                    with pytest.raises(asyncio.CancelledError):
                        await recall_task
                assert prep_exited_d.is_set() is True
                assert rt.active_queries == 0
                after_cancel = await arecall_payload(rt, query_a, top_k=2, allow_scout=False)
                assert after_cancel["results"] == sync_ref["results"]

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_recall_batched_tref_facets_single_http_call_and_reload_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path / "batched_trefs"), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha_lattice.md").write_text(
            "# Alpha Lattice\nAlpha Lattice cryogenic actuator telemetry.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta_coupler.md").write_text(
            "# Beta Coupler\nBeta Coupler superconducting valve calibration.\n", encoding="utf-8"
        )
        for k in range(4):
            (cfg.corpus_root / f"filler_{k}.md").write_text(
                f"# Filler {k}\nStandard basalt archive record {k}.\n", encoding="utf-8"
            )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=None, enable_scout=False) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)
                idx = get_retrieval_index(rt)
                q_single = "Alpha Lattice telemetry summary"
                q_multi = "Compare Alpha Lattice with Beta Coupler"
                assert yr.extract_verified_tref_titles(idx, q_single) == ()
                assert yr.extract_verified_tref_titles(idx, q_multi) == ("alpha lattice", "beta coupler")

                orig_acall = rt.embed_fn.acall
                orig_search = yr.search_index
                task_mode = rt.config.embedding_task_mode

                # 1. Async <2 verified q_trefs -> 1 HTTP call, 1 embed input, facet_q_vecs=None
                acall_batches: list[list[str]] = []
                search_facets: list[Any] = []

                async def _spy_acall(texts: list[str]) -> NDArray[np.float32]:
                    acall_batches.append(list(texts))
                    return await orig_acall(texts)

                def _spy_search(*args: Any, **kwargs: Any) -> Any:
                    search_facets.append(kwargs.get("facet_q_vecs"))
                    return orig_search(*args, **kwargs)

                with monkeypatch.context() as mp:
                    mp.setattr(rt.embed_fn, "acall", _spy_acall)
                    mp.setattr(yr, "search_index", _spy_search)
                    await arecall_payload(rt, q_single, top_k=2, allow_scout=False)
                assert len(acall_batches) == 1
                assert len(acall_batches[0]) == 1
                assert search_facets == [None]

                # 2. Async >=2 verified q_trefs -> strictly 1 batched HTTP call with [q, *facet_titles]
                acall_batches.clear()
                search_facets.clear()
                with monkeypatch.context() as mp:
                    mp.setattr(rt.embed_fn, "acall", _spy_acall)
                    mp.setattr(yr, "search_index", _spy_search)
                    await arecall_payload(rt, q_multi, top_k=2, allow_scout=False)
                assert len(acall_batches) == 1
                assert acall_batches[0] == [
                    format_query_for_embedding(q_multi, task_mode),
                    format_query_for_embedding("alpha lattice", task_mode),
                    format_query_for_embedding("beta coupler", task_mode),
                ]
                assert len(search_facets) == 1 and search_facets[0] is not None
                assert search_facets[0].shape == (2, idx.dim)

                # 3. Sync recall_core_sync mirrors the exact same 1-call batching for <2 and >=2
                sync_batches: list[list[str]] = []
                orig_cls_call = OpenAIBatchEmbedder.__call__

                def _spy_call(self_emb: OpenAIBatchEmbedder, texts: list[str]) -> NDArray[np.float32]:
                    sync_batches.append(list(texts))
                    return orig_cls_call(self_emb, texts)

                search_facets.clear()
                emb_http_before = state["embeddings"]
                with monkeypatch.context() as mp:
                    mp.setattr(OpenAIBatchEmbedder, "__call__", _spy_call)
                    mp.setattr(yr, "search_index", _spy_search)
                    await asyncio.to_thread(recall_core_sync, rt, q_single, top_k=2)
                    await asyncio.to_thread(recall_core_sync, rt, q_multi, top_k=2)
                assert state["embeddings"] - emb_http_before == 2
                assert len(sync_batches) == 2
                assert len(sync_batches[0]) == 1
                assert sync_batches[1] == acall_batches[0]
                assert search_facets[0] is None
                assert search_facets[1] is not None and search_facets[1].shape == (2, idx.dim)

                # 4. Midflight index_generation bump discards stale facet_q_vecs alongside Stage1LexPrep
                search_kwargs_reload: list[dict[str, Any]] = []

                async def _reloading_acall(texts: list[str]) -> NDArray[np.float32]:
                    res = await orig_acall(texts)
                    with rt.index_lock:
                        rt.index_generation += 1
                    return res

                def _spy_search_reload(*args: Any, **kwargs: Any) -> Any:
                    search_kwargs_reload.append(
                        {"lex_prep": kwargs.get("lex_prep"), "facet_q_vecs": kwargs.get("facet_q_vecs")}
                    )
                    return orig_search(*args, **kwargs)

                with monkeypatch.context() as mp:
                    mp.setattr(rt.embed_fn, "acall", _reloading_acall)
                    mp.setattr(yr, "search_index", _spy_search_reload)
                    await arecall_payload(rt, q_multi, top_k=2, allow_scout=False)
                assert search_kwargs_reload == [{"lex_prep": None, "facet_q_vecs": None}]

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_recall_batch_embed_shape_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg = replace(_cfg(tmp_path / "batched_tref_errs"), base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha_lattice.md").write_text(
            "# Alpha Lattice\nAlpha Lattice cryogenic actuator telemetry.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta_coupler.md").write_text(
            "# Beta Coupler\nBeta Coupler superconducting valve calibration.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=False, wait_for_ready=True, lm=None, enable_scout=False) as rt:
                assert isinstance(rt.embed_fn, OpenAIBatchEmbedder)
                idx = get_retrieval_index(rt)
                q_multi = "Compare Alpha Lattice with Beta Coupler"

                async def _empty_acall(_texts: list[str]) -> NDArray[np.float32]:
                    return np.zeros((0, idx.dim), dtype=np.float32)

                async def _short_acall(_texts: list[str]) -> NDArray[np.float32]:
                    return np.ones((1, idx.dim), dtype=np.float32)

                async def _1d_acall(_texts: list[str]) -> NDArray[np.float32]:
                    return np.ones(idx.dim, dtype=np.float32)

                for bad_acall in (_empty_acall, _short_acall, _1d_acall):
                    with monkeypatch.context() as mp:
                        mp.setattr(rt.embed_fn, "acall", bad_acall)
                        with pytest.raises(YawRuntimeError) as exc_emb:
                            await arecall_payload(rt, q_multi, top_k=2, allow_scout=False)
                        assert exc_emb.value.code == "MODEL_ERROR"

                with monkeypatch.context() as mp:
                    mp.setattr(
                        OpenAIBatchEmbedder, "__call__", lambda _self, _texts: np.ones((1, idx.dim), dtype=np.float32)
                    )
                    with pytest.raises(YawRuntimeError) as exc_sync_emb:
                        await asyncio.to_thread(recall_core_sync, rt, q_multi, top_k=2)
                    assert exc_sync_emb.value.code == "MODEL_ERROR"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
