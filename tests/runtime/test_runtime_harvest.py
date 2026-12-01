"""Unmocked integration tests for YawRuntime lifecycle, live WAL data_version swaps, and FastMCP dependency gate."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import pytest

import yaw.runtime as yaw_runtime
import yaw.runtime.harvest as rt_harvest
import yaw.runtime.recall_ops as rt_recall
import yaw.runtime.scout as rt_scout
import yaw.runtime.state as rt_state
import yaw.runtime.wiki_heal as rt_wiki_heal
from tests.runtime.conftest import APOLLO_DOCS, SINGLE_DOC
from tests.runtime.runtime_helpers import (
    _cfg,
    seed_corpus_dir,
)
from tests.wire_replay import start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    SearchResult,
    hydrate_chunk_ids,
)
from yaw.runtime import (
    ScoutQueueItem,
    aread_chunk_payload,
    arecall_payload,
    get_retrieval_index,
    get_ro_conn,
    runtime_lifespan,
    wait_for_scout_idle,
)
from yaw.wiki import create_lm, should_queue_scout


def test_gate1_should_queue_recall_scout_facet_and_dispersion_triggers(
    ro_apollo_rt: tuple[asyncio.Runner, yaw_runtime.YawRuntime],
) -> None:
    runner, rt = ro_apollo_rt

    async def _run() -> None:
        idx = get_retrieval_index(rt)
        _, sr_sharp, pass_sharp, _, _ = await rt_recall._arecall_core(rt, "Apollo lunar moon", top_k=1)
        assert should_queue_scout(sr_sharp, pass_sharp, query="Apollo lunar moon", index=idx) is False

        _, sr_facet, pass_facet, _, _ = await rt_recall._arecall_core(rt, "Apollo lunar valve", top_k=1)
        assert should_queue_scout(sr_facet, pass_facet, query="Apollo lunar valve", index=idx) is True

        _, sr_disp, pass_disp, _, _ = await rt_recall._arecall_core(rt, "Orbital booster specification", top_k=5)
        assert should_queue_scout(sr_disp, pass_disp, query="Orbital booster specification", index=idx) is True

    runner.run(_run())


def test_gate1_passive_navigation_harvesting_and_counterfactual_gates(tmp_path: Path) -> None:
    def _novelty_fail_chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        blob = json.dumps(req.get("messages", []))
        cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]", blob)))
        assert len(cids) >= 2
        args = {
            "slug": "no-novelty",
            "pref_label": "No Novelty",
            "alt_labels": "orbital",
            "related_titles": "Orbital Note 0",
            "kind": "concept",
            "body": f"Repeats top hits only [chunk_id={cids[0]}] [chunk_id={cids[1]}].",
        }
        return 200, tool_reply("Submit", [{"name": "submit", "args": args}])

    srv, state = start_wire_replay_server(chat_responder=_novelty_fail_chat)
    try:
        cfg = _cfg(
            tmp_path,
            base_url=state["base_url"],
            wiki_root=tmp_path / "wiki",
            corpus_root=tmp_path / "corpus",
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        wiki_root = cfg.wiki_root
        cfg.corpus_root.mkdir(parents=True)
        wiki_root.mkdir(parents=True)
        (cfg.corpus_root / "apollo.md").write_text("# Apollo\nApollo lunar moon record.\n", encoding="utf-8")
        for i in range(6):
            (cfg.corpus_root / f"bg_{i}.md").write_text(
                f"# Apollo Bg {i}\nApollo lunar moon archive {i}.\n", encoding="utf-8"
            )
        (cfg.corpus_root / "cryo.md").write_text("# Cryo\nCryo helium superfluid reserve.\n", encoding="utf-8")

        async def _run() -> None:
            async with runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=topic_embed) as rt:
                idx = get_retrieval_index(rt)
                apollo_cid = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "apollo.md")
                cryo_cid = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "cryo.md")
                await arecall_payload(rt, "Apollo lunar moon", top_k=1, allow_scout=True)
                await aread_chunk_payload(rt, cryo_cid)
                with rt.state_lock:
                    assert any(cryo_cid in entry[2] for entry in rt.nav_harvested)
                assert await wait_for_scout_idle(rt, timeout=20.0)
                # Novelty gate drops cards repeating only top-5 chunk_id=[apollo_cid]
                assert not (wiki_root / "no-novelty.md").exists()
                assert apollo_cid != cryo_cid

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_off_loop_enqueue_scout_query_and_harvest_navigation_thread_safety(tmp_path: Path) -> None:
    cfg = seed_corpus_dir(tmp_path / "thread_scout", APOLLO_DOCS)

    async def _run() -> None:
        async with runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            embed_fn=topic_embed,
            lm=None,
            enable_scout=False,
        ) as rt:
            # Attach bounded scout_queue without starting a background consumer to observe items directly.
            rt.scout_queue = asyncio.Queue(maxsize=2)
            idx = get_retrieval_index(rt)
            assert idx.size >= 2
            db_path, corpus_root, _ = rt_state.resolve_rt_paths(rt)
            conn = get_ro_conn(rt, db_path)
            p_all = hydrate_chunk_ids(
                idx, [(int(idx.chunk_ids[0]), 1.0), (int(idx.chunk_ids[1]), 0.9)], corpus_root, conn=conn
            )
            assert len(p_all) == 2
            gen = rt.index_generation

            # Record a recall with top5=[p_all[0]], then harvest p_all[1] from a background thread.
            rt_harvest._record_recall_for_harvest(rt, idx, "off loop harvest query", None, (p_all[0],), (), gen)

            results: dict[str, Any] = {}

            def _worker() -> None:
                rt_harvest.harvest_navigation(rt, (p_all[1],), allow_scout=True)
                results["direct_ok"] = rt_harvest._enqueue_scout_query(
                    rt, "second off loop query", (p_all[0],), (), gen
                )
                # Queue is maxsize=2; third off-loop item must see reserved capacity full and return False.
                results["full_scheduled"] = rt_harvest._enqueue_scout_query(
                    rt, "overflow off loop query", (p_all[0],), (), gen
                )

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert results["direct_ok"] is True
            assert results["full_scheduled"] is False

            # Yield to the event loop so call_soon_threadsafe callbacks execute on rt.async_loop.
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            items: list[ScoutQueueItem] = []
            while not rt.scout_queue.empty():
                items.append(rt.scout_queue.get_nowait())
            assert [it[0] for it in items] == ["off loop harvest query", "second off loop query"]
            with rt.state_lock:
                assert "overflow off loop query" not in rt.scout_seen_queries

            # After draining queue, the overflow query can now be re-enqueued cleanly.
            def _retry_worker() -> None:
                results["retry_ok"] = rt_harvest._enqueue_scout_query(
                    rt, "overflow off loop query", (p_all[0],), (), gen
                )

            t2 = threading.Thread(target=_retry_worker)
            t2.start()
            t2.join(timeout=5.0)
            assert results["retry_ok"] is True
            await asyncio.sleep(0)
            assert rt.scout_queue.get_nowait()[0] == "overflow off loop query"

            # Closed loop handles RuntimeError cleanly and rolls back seen reservation.
            closed_loop = asyncio.new_event_loop()
            closed_loop.close()
            saved_loop = rt.async_loop
            rt.async_loop = closed_loop
            try:
                assert rt_harvest._enqueue_scout_query(rt, "closed loop query", (p_all[0],), (), gen) is False
                with rt.state_lock:
                    assert "closed loop query" not in rt.scout_seen_queries
            finally:
                rt.async_loop = saved_loop

    asyncio.run(_run())


def test_fast_recall_leaves_harvest_and_scout_queue_untouched(
    ro_apollo_rt: tuple[asyncio.Runner, yaw_runtime.YawRuntime],
) -> None:
    runner, rt = ro_apollo_rt

    async def _run() -> None:
        rt.scout_queue = asyncio.Queue(maxsize=8)
        payload = await arecall_payload(rt, "unrelated hook probe", top_k=2, allow_scout=True, fast=True)
        assert payload["results"]
        assert payload.get("card_queued") is not True
        with rt.state_lock:
            assert len(rt.nav_recent_recalls) == 0
            assert rt.scout_queue.empty()

    runner.run(_run())


def test_record_recall_for_harvest_island_deduped_top5_prevents_false_harvest(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, corpus_root=tmp_path / "corpus", chunk_size=60, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    # Build one multi-chunk AST section (5 chunks sharing an AST island) and one separate document.
    (cfg.corpus_root / "island.py").write_text(
        "def big_fn():\n" + "".join(f"    val_{i} = 'apollo orbital telemetry {i}'\n" for i in range(18)),
        encoding="utf-8",
    )
    (cfg.corpus_root / "other.md").write_text("# Other\nCryo xenon reserve note.\n", encoding="utf-8")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            island_pos = [p for p in range(idx.size) if idx.rel_path_at(p) == "island.py"]
            other_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "other.md")
            assert len(island_pos) >= 5
            db_path, corpus_root, _ = rt_state.resolve_rt_paths(rt)
            conn = get_ro_conn(rt, db_path)
            island_cids = [int(idx.chunk_ids[p]) for p in island_pos[:5]]
            other_cid = int(idx.chunk_ids[other_pos])
            # res.ranked[:5] contains only island chunks; after island dedup rank 2 is other_cid.
            ranked = tuple((cid, 1.0 - 0.05 * i) for i, cid in enumerate((*island_cids, other_cid)))
            sr = SearchResult(
                ranked=ranked, log_bf=2.0, max_chunk_score=1.0, top1_cosine=0.8, d_eff=8.0, n_candidates=6
            )
            p_top2 = hydrate_chunk_ids(idx, [(island_cids[0], 1.0), (other_cid, 0.75)], corpus_root, conn=conn)
            assert len(p_top2) == 2
            gen = rt.index_generation
            rt_harvest._record_recall_for_harvest(rt, idx, "island dedup probe", sr, p_top2, (), gen)
            with rt.state_lock:
                _, top5_cids, _, _, _ = rt.nav_recent_recalls["default"][-1]
            assert other_cid in top5_cids
            rt_harvest.harvest_navigation(rt, (p_top2[1],), allow_scout=True)
            with rt.state_lock:
                assert len(rt.nav_harvested) == 0

    asyncio.run(_run())


def test_session_scoped_harvest_isolation_and_enriched_enqueue(tmp_path: Path) -> None:
    cfg = seed_corpus_dir(tmp_path / "sess_iso", APOLLO_DOCS)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            cid_b = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "cryo.md")])
            rt.scout_queue = asyncio.Queue(maxsize=8)
            rt.async_loop = asyncio.get_running_loop()

            await arecall_payload(rt, "orbital booster", top_k=1, allow_scout=True, session_key="sess-a")
            await arecall_payload(rt, "apollo valve", top_k=1, allow_scout=True, session_key="sess-b")
            assert rt.scout_queue.qsize() == 2

            # sess-a reads cid_b -> must correlate with sess-a's recall and STILL enqueue enriched tail
            await aread_chunk_payload(rt, cid_b, session_key="sess-a")
            await asyncio.sleep(0)
            assert rt.scout_queue.qsize() == 3
            assert rt.nav_harvested[-1][0] == "orbital booster"
            assert cid_b in rt.nav_harvested[-1][2]

            # Repeating the identical harvest deduplicates cleanly via nav_seen_harvests
            await aread_chunk_payload(rt, cid_b, session_key="sess-a")
            await asyncio.sleep(0)
            assert rt.scout_queue.qsize() == 3

            drained = [rt.scout_queue.get_nowait() for _ in range(3)]
            assert drained[0][0] == "orbital booster"
            assert drained[1][0] == "apollo valve"
            assert drained[2][0] == "orbital booster"
            assert cid_b in {cid for cid, _ in drained[2][2]}

    asyncio.run(_run())


def test_session_hook_allowed_hosts_header_and_scout_slug_validated_before_disk_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.runtime.hook_mcp as rt_hook_mcp

    # 1. Hook Host header override on non-loopback non-wildcard host with allowed_hosts
    toml_path = tmp_path / "yaw.toml"
    toml_path.write_text(
        '[runtime]\nhttp_host = "10.0.0.5"\nhttp_port = 14444\nallowed_hosts = ["yaw.internal"]\n',
        encoding="utf-8",
    )
    assert rt_hook_mcp.resolve_mcp_url(config_path=toml_path) == "http://10.0.0.5:14444/mcp"
    assert rt_hook_mcp.resolve_host_header("http://10.0.0.5:14444/mcp", toml_path) == "yaw.internal:14444"
    assert rt_hook_mcp.resolve_host_header("http://127.0.0.1:14444/mcp", toml_path) is None

    seen_hosts: list[str] = []

    class _HostInspectHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            seen_hosts.append(str(self.headers.get("Host") or ""))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _HostInspectHandler)
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        # Simulate non-loopback hostname routing to our loopback test handler via _open_mcp_connection
        orig_open = rt_hook_mcp._open_mcp_connection

        def _redirect_open(url: str, *, timeout: float) -> Any:
            return orig_open(url.replace("10.0.0.5:14444", f"127.0.0.1:{srv.server_port}"), timeout=timeout)

        with monkeypatch.context() as mp:
            mp.setattr(rt_hook_mcp, "_open_mcp_connection", _redirect_open)
            res = rt_hook_mcp.mcp_call(
                "http://10.0.0.5:14444/mcp", "resources/read", {"uri": "yaw://status"}, config_path=toml_path
            )
        assert res == {"ok": True}
        assert seen_hosts and all(h == "yaw.internal:14444" for h in seen_hosts)
    finally:
        srv.shutdown()
        srv.server_close()
        srv_t.join(timeout=5.0)

    # 2. process_scout_item validates slug BEFORE probing disk for target_rel
    cfg = seed_corpus_dir(tmp_path / "slug_guard", SINGLE_DOC)

    async def _verify_slug() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            assert hasattr(yaw_runtime, "build_dspy_tools")
            idx = get_retrieval_index(rt)
            cid = int(idx.chunk_ids[0])
            db_path, corpus_root, _ = rt_state.resolve_rt_paths(rt)
            hits = hydrate_chunk_ids(idx, [(cid, 1.0)], corpus_root, conn=get_ro_conn(rt, db_path))
            probed: list[str] = []

            def _forbid_probe(*args: Any, **_kwargs: Any) -> Any:
                probed.append(str(args))
                raise AssertionError("disk probe must not run on invalid unvalidated slug")

            monkeypatch.setattr(rt_scout, "_can_write_scout_card_sync", _forbid_probe)
            monkeypatch.setattr(
                rt_scout,
                "synthesize_scout_card",
                lambda *_a, **_kw: ("../escape", "Bad Slug", f"Body [chunk_id={cid}].", "note", (cid,)),
            )
            rt.lm = create_lm(cfg)
            with pytest.raises(YawRuntimeError) as exc_slug:
                await rt_scout.process_scout_item(rt, ("q", hits, (), rt.index_generation, None), rt.lm)
            assert exc_slug.value.code == "INVALID_INPUT"
            assert probed == []

    asyncio.run(_verify_slug())


def test_scout_queue_reserved_order_and_heal_reservation_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = seed_corpus_dir(tmp_path / "reserve_contention", APOLLO_DOCS)
    assert cfg.wiki_root is not None
    stale_card = cfg.wiki_root / "apollo-card.md"
    stale_card.write_text(
        "---\n"
        "stale: true\n"
        "sources:\n"
        "  - rel_path: sharp.md\n"
        "    start_line: 1\n"
        "    end_line: 2\n"
        '    source_hash: "' + "0" * 64 + '"\n'
        "---\n\n# Apollo Card\nStale body.\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            cid = int(idx.chunk_ids[next(p for p in range(idx.size) if idx.rel_path_at(p) == "sharp.md")])
            db_path, corpus_root, wiki_root = rt_state.resolve_rt_paths(rt)
            assert wiki_root is not None
            hits = hydrate_chunk_ids(idx, [(cid, 1.0)], corpus_root, conn=get_ro_conn(rt, db_path), wiki_root=wiki_root)
            rt.scout_queue = asyncio.Queue(maxsize=1)

            # 1. _put_scout_item_on_loop must keep scout_queue_reserved >= 1 until AFTER put_nowait runs.
            reserved_during_put: list[int] = []
            orig_put = rt.scout_queue.put_nowait

            def _recording_put(item: Any) -> None:
                reserved_during_put.append(rt.scout_queue_reserved)
                orig_put(item)

            with monkeypatch.context() as mp:
                mp.setattr(rt.scout_queue, "put_nowait", _recording_put)
                with rt.state_lock:
                    rt.scout_queue_reserved = 1
                item = ("apollo order", hits, (), rt.index_generation, None)
                assert rt_harvest._put_scout_item_on_loop(rt, item, "apollo order", reserved=True) is True
                assert reserved_during_put == [1]
                assert rt.scout_queue_reserved == 0
            assert rt.scout_queue.get_nowait()[0] == "apollo order"

            # 2. Off-loop recall reserves maxsize=1 slot; _enqueue_heal_items must respect it and skip healing.
            rt.scout_seen_queries.clear()
            loop = asyncio.get_running_loop()
            orig_cst = loop.call_soon_threadsafe
            deferred_puts: list[tuple[Any, tuple[Any, ...]]] = []

            def _defer_scout_put(callback: Any, *args: Any, **kwargs: Any) -> Any:
                if callback is rt_harvest._put_scout_item_on_loop:
                    deferred_puts.append((callback, args))
                    return None
                return orig_cst(callback, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(loop, "call_soon_threadsafe", _defer_scout_put)
                recall_out = await asyncio.to_thread(
                    yaw_runtime.recall_payload_sync,
                    rt,
                    "orbital booster",
                    top_k=1,
                    allow_scout=True,
                    session_key="offloop",
                )
            assert recall_out["card_queued"] is True
            assert len(deferred_puts) == 1
            assert rt.scout_queue.qsize() == 0
            assert rt.scout_queue_reserved == 1

            queued, skipped = await rt_wiki_heal._enqueue_heal_items(
                rt, ["apollo-card.md"], db_path, corpus_root, wiki_root
            )
            assert queued == []
            assert skipped == ["apollo-card.md"]
            assert rt.scout_queue.qsize() == 0

            # Flush deferred call_soon_threadsafe callback on the event loop; reserved recall item lands cleanly.
            cb, args = deferred_puts[0]
            assert cb(*args) is True
            assert rt.scout_queue_reserved == 0
            assert rt.scout_queue.qsize() == 1
            assert rt.scout_queue.get_nowait()[0] == "orbital booster"

    asyncio.run(_run())
