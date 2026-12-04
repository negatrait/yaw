"""Tests for aask_runtime provenance drift, caching, and concurrent session isolation."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import dspy
import pytest

from tests.qa.qa_helpers import (
    make_cfg as _make_cfg,
)
from tests.qa.qa_helpers import (
    open_qa_runtime as _open_qa_runtime,
)
from tests.wire_replay import start_wire_replay_server, tool_reply, topic_embed
from yaw.core import (
    YawRuntimeError,
)
from yaw.qa import (
    ABSTAIN_REPLY,
    aask_runtime,
    collect_tool_history,
    make_qa_tools,
)
from yaw.runtime import (
    get_retrieval_index,
    runtime_lifespan,
    write_wiki_and_sync,
)
from yaw.wiki import WikiCardSource, create_lm, write_wiki_card

_CID_IN_PROMPT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def test_qa_tools_and_ask_question_enforce_wiki_card_provenance_drift(tmp_path: Path) -> None:
    from cocoindex.connectorkits.fingerprint import fingerprint_str

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    src_text = "# Core\nApollo nominal telemetry fact."
    (corpus_dir / "core.md").write_text(src_text + "\n", encoding="utf-8")
    (corpus_dir / "peer.md").write_text(
        "# Peer Note\nPeer Note cites Stale QA Card for Zirconium telemetry verification.\n",
        encoding="utf-8",
    )
    src_hash = fingerprint_str(src_text).hex()
    write_wiki_card(
        wiki_dir,
        "stale-qa-card",
        "Stale QA Card",
        "Zirconium thruster synthesis quoting Core.",
        sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash=src_hash)],
    )
    cfg = _make_cfg(tmp_path, corpus_root=corpus_dir, wiki_root=wiki_dir)

    def _cite_stale_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Read", [{"name": "read_chunk", "args": {"chunk_id": wiki_cid_box[0]}}])
        return 200, tool_reply(
            "Submit", [{"name": "submit", "args": {"answer": f"Stale [chunk_id={wiki_cid_box[0]}]"}}]
        )

    wiki_cid_box = [0]
    srv, state = start_wire_replay_server(chat_responder=_cite_stale_responder)
    try:
        qa_cfg = replace(cfg, base_url=state["base_url"], qa_model="openai/mock-qa")

        async def _run() -> None:
            async with _open_qa_runtime(qa_cfg, lm=create_lm(qa_cfg)) as rt:
                idx = get_retrieval_index(rt)
                wiki_cid = next(
                    int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "wiki:stale-qa-card.md"
                )
                core_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "core.md")
                peer_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "peer.md")
                wiki_cid_box[0] = wiki_cid

                # Drift core.md on disk WITHOUT touching wiki/stale-qa-card.md itself!
                (corpus_dir / "core.md").write_text("# Core\nDrifted after wiki synthesis.\n", encoding="utf-8")

                search_fn, grep_fn, exp_fn, read_fn = (t.func for t in make_qa_tools(rt))

                def _check_tools() -> None:
                    for out in (
                        search_fn("Zirconium thruster", top_k=5),
                        grep_fn("Zirconium", top_k=5),
                        exp_fn(peer_cid, top_k=5),
                        read_fn(wiki_cid),
                    ):
                        assert "[STALE ON DISK] wiki:stale-qa-card.md" in out
                        assert "Zirconium thruster synthesis" not in out
                    direct_stale_out = read_fn(core_cid)
                    assert "[STALE ON DISK] core.md" in direct_stale_out
                    assert "Apollo nominal" not in direct_stale_out

                await asyncio.to_thread(_check_tools)

                with pytest.raises(YawRuntimeError) as exc_stale_cite:
                    await aask_runtime(rt, "What happened?")
                assert exc_stale_cite.value.code == "CONSISTENCY_ERROR"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_qa_abstention_after_stale_view_and_ast_island_budget(tmp_path: Path) -> None:
    import inspect

    from cocoindex.connectorkits.fingerprint import fingerprint_str

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    src_text = "# Core\nApollo nominal telemetry fact."
    (corpus_dir / "core.md").write_text(src_text + "\n", encoding="utf-8")
    big_lines = [f"QuantumCalibUnique calibration line {i:03d} with unique details." for i in range(1, 90)]
    (corpus_dir / "island.md").write_text("# Giant Island\n" + "\n".join(big_lines) + "\n", encoding="utf-8")
    src_hash = fingerprint_str(src_text).hex()
    write_wiki_card(
        wiki_dir,
        "stale-abstain-card",
        "Stale Abstain Card",
        "Zirconium thruster synthesis quoting Core.",
        sources=[WikiCardSource(rel_path="core.md", start_line=1, end_line=2, source_hash=src_hash)],
    )
    cfg = _make_cfg(tmp_path, corpus_root=corpus_dir, wiki_root=wiki_dir, chunk_size=500, chunk_overlap=0)

    abstain_mode = {"reply": "Insufficient references in corpus."}

    def _abstain_after_stale_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Zirconium"}}])
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": abstain_mode["reply"]}}])

    srv, state = start_wire_replay_server(chat_responder=_abstain_after_stale_responder)
    try:
        qa_cfg = replace(cfg, base_url=state["base_url"], qa_model="openai/mock-qa")

        async def _run() -> None:
            async with _open_qa_runtime(qa_cfg, lm=create_lm(qa_cfg)) as rt:
                idx = get_retrieval_index(rt)
                island_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "island.md")
                (corpus_dir / "core.md").write_text("# Core\nDrifted after wiki synthesis.\n", encoding="utf-8")

                # Abstaining after retrieving a [STALE ON DISK] wiki card succeeds cleanly with empty citations
                res = await aask_runtime(rt, "What is Zirconium?")
                assert res.answer == ABSTAIN_REPLY
                assert res.citations == ()
                assert res.passages == ()

                # Abstaining with a hallucinated chunk_id still fails fast with MODEL_ERROR
                abstain_mode["reply"] = f"{ABSTAIN_REPLY} [chunk_id=999999]"
                with pytest.raises(YawRuntimeError) as exc_bad:
                    await aask_runtime(rt, "What is Zirconium?")
                assert exc_bad.value.code == "MODEL_ERROR"

                with pytest.raises(YawRuntimeError) as exc_budget:
                    make_qa_tools(rt, max_chars=-1)
                assert exc_budget.value.code == "INVALID_INPUT"

                tools = make_qa_tools(rt, allow_scout=False)
                assert [inspect.signature(t.func).parameters["top_k"].default for t in tools[:3]] == [None, 6, 5]
                search_fn, grep_fn, _exp_fn, read_fn = (t.func for t in tools)
                tight_search, tight_grep, _, _ = (t.func for t in make_qa_tools(rt, max_chars=220, allow_scout=False))

                def _check_budget() -> None:
                    s_out = search_fn("QuantumCalibUnique")
                    g_out = grep_fn("QuantumCalibUnique", top_k=2)
                    r_out = read_fn(island_cid)
                    assert "QuantumCalibUnique" in s_out and "QuantumCalibUnique" in r_out
                    assert "[... lines " not in s_out and "[... lines " not in g_out
                    assert "[... lines " not in r_out
                    assert "[... lines " in tight_search("QuantumCalibUnique")
                    assert "[... lines " in tight_grep("QuantumCalibUnique", top_k=2)

                await asyncio.to_thread(_check_budget)

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_qa_accepts_fresh_wiki_inline_primary_citations_and_rejects_ungrounded_or_stale(tmp_path: Path) -> None:
    from cocoindex.connectorkits.fingerprint import fingerprint_str

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    src_text = "# SoulStice\nAshley J. Llorens (SoulStice) was born in Chicago, IL."
    (corpus_dir / "soulstice.md").write_text(src_text + "\n", encoding="utf-8")
    cfg = _make_cfg(tmp_path, corpus_root=corpus_dir, wiki_root=wiki_dir)

    async def _discover_primary_cid() -> int:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            return next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "soulstice.md")

    primary_cid = asyncio.run(_discover_primary_cid())
    src_hash = fingerprint_str(src_text).hex()
    write_wiki_card(
        wiki_dir,
        "soulstice",
        "SoulStice",
        f"Ashley J. Llorens (SoulStice) was born in Chicago, IL [chunk_id={primary_cid}] (phantom [chunk_id=999999]).",
        sources=[WikiCardSource(rel_path="soulstice.md", start_line=1, end_line=2, source_hash=src_hash)],
    )

    wiki_cid_box = [0]
    answer_box = [""]

    def _wiki_cite_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        if "tool" not in [m.get("role") for m in msgs]:
            return 200, tool_reply("Read wiki card", [{"name": "read_chunk", "args": {"chunk_id": wiki_cid_box[0]}}])
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": answer_box[0]}}])

    srv, state = start_wire_replay_server(chat_responder=_wiki_cite_responder)
    try:
        qa_cfg = replace(cfg, base_url=state["base_url"], qa_model="openai/mock-qa")

        async def _run() -> None:
            async with _open_qa_runtime(qa_cfg, lm=create_lm(qa_cfg)) as rt:
                idx = get_retrieval_index(rt)
                wiki_cid = next(
                    int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "wiki:soulstice.md"
                )
                wiki_cid_box[0] = wiki_cid

                # 1. Citing a real primary [chunk_id=<int>] observed inside a fresh hydrated wiki: card succeeds
                # and hydrates/verifies the primary chunk directly from disk.
                answer_box[0] = f"Chicago, IL [chunk_id={primary_cid}]"
                res = await aask_runtime(rt, "Where was SoulStice born?")
                assert res.answer == f"Chicago, IL [chunk_id={primary_cid}]"
                assert len(res.passages) == 1
                assert res.passages[0].pointer.chunk_id == primary_cid
                assert res.passages[0].pointer.rel_posix_path == "soulstice.md"
                assert not res.passages[0].stale_on_disk
                assert "Chicago, IL" in res.passages[0].text

                # 2. Citing a phantom [chunk_id=999999] (even if mentioned inside the wiki: card) raises MODEL_ERROR.
                answer_box[0] = f"Chicago, IL [chunk_id={primary_cid}] [chunk_id=999999]"
                with pytest.raises(YawRuntimeError) as exc_phantom:
                    await aask_runtime(rt, "Where was SoulStice born?")
                assert exc_phantom.value.code == "MODEL_ERROR"
                assert "999999" in str(exc_phantom.value)

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Non-wiki: inline IDs, [STALE ON DISK] wiki blocks, and trailing next:/links:/scout: metadata are excluded.
    pred = dspy.Prediction(
        answer="Test",
        history=dspy.History(
            messages=[
                {
                    "tool_calls": {
                        "tool_calls": [
                            {"id": "c-1", "name": "search_passages"},
                            {"id": "c-2", "name": "read_chunk"},
                            {"id": "c-3", "name": "search_passages"},
                        ],
                        "tool_call_results": [
                            {
                                "tool_call_id": "c-1",
                                "value": (
                                    "[chunk_id=10] (corpus.md:1-3) score=0.900:\n"
                                    "Non-wiki raw text [chunk_id=111].\n\n"
                                    "[chunk_id=20] (wiki:stale.md:1-4) score=0.850:\n"
                                    "[STALE ON DISK] wiki:stale.md [chunk_id=222]"
                                ),
                            },
                            {
                                "tool_call_id": "c-2",
                                "value": (
                                    "certainty: log_bf=2.100 coverage=0.800\n"
                                    "gaps: in corpus (not shown): [chunk_id=888] | not in corpus: quasar\n"
                                    "[chunk_id=30] (wiki:fresh.md:1-4) score=0.750:\n"
                                    "Verified fact [chunk_id=333].\n"
                                    "gaps: not in corpus: [chunk_id=889]\n"
                                    'next: 444 "Neighbor [chunk_id=555]" (0.600)\n'
                                    'links: 30 "Fresh" -> 666 "Target [chunk_id=778]"\n'
                                    "scout: queued"
                                ),
                            },
                            {
                                "tool_call_id": "c-3",
                                "value": (
                                    "[chunk_id=31] (wiki:multi.md:1-4) score=0.800:\n"
                                    "First block [chunk_id=334].\n\n"
                                    "[chunk_id=40] (other.md:1-2) score=0.500:\n"
                                    "Second block [chunk_id=777]."
                                ),
                            },
                        ],
                    }
                }
            ]
        ),
    )
    _, call_count, seen = collect_tool_history(pred)
    assert call_count == 3
    assert seen == {
        10: (0.9, 0),
        20: (0.85, 1),
        30: (0.75, 2),
        333: (0.75, 3),
        31: (0.8, 4),
        334: (0.8, 5),
        40: (0.5, 6),
    }
    for excluded_cid in (111, 222, 444, 555, 666, 777):
        assert excluded_cid not in seen


def test_aask_runtime_accepts_mid_episode_synced_wiki_citation_and_rejects_phantom(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    (corpus_dir / "core.md").write_text("# Core\nZephyrTelemetry baseline nominal.\n", encoding="utf-8")
    cfg = _make_cfg(tmp_path, corpus_root=corpus_dir, wiki_root=wiki_dir, chunk_size=500, chunk_overlap=0)

    episode_state: dict[str, Any] = {
        "rt": None,
        "loop": None,
        "core_cid": 0,
        "initial_idx": None,
        "synced_wiki_cid": 0,
        "cite_phantom": False,
    }

    def _mid_episode_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not tool_msgs:
            if episode_state["synced_wiki_cid"] == 0:
                rt_obj = episode_state["rt"]
                loop_obj = episode_state["loop"]
                assert rt_obj is not None and loop_obj is not None
                written = asyncio.run_coroutine_threadsafe(
                    write_wiki_and_sync(
                        rt_obj,
                        slug="mid-episode-card",
                        title="Mid Episode Synthesis",
                        body="CobaltBeacon91 synthesis confirmed from Core.",
                        source_chunk_ids=[int(episode_state["core_cid"])],
                    ),
                    loop_obj,
                ).result(timeout=15.0)
                assert written["synced"] is True
            return 200, tool_reply(
                "Grep fresh wiki synthesis",
                [{"name": "lexical_grep", "args": {"query": "CobaltBeacon91", "top_k": 5}}],
            )
        tool_text = str(tool_msgs[-1].get("content", ""))
        match = _CID_IN_PROMPT_RE.search(tool_text)
        assert match is not None, f"Expected [chunk_id=...] in tool output, got: {tool_text}"
        new_wiki_cid = int(match.group(1))
        initial_idx = episode_state["initial_idx"]
        assert initial_idx is not None and initial_idx.pos_of(new_wiki_cid) is None
        episode_state["synced_wiki_cid"] = new_wiki_cid
        if episode_state["cite_phantom"]:
            return 200, tool_reply(
                "Submit with phantom",
                [{"name": "submit", "args": {"answer": f"CobaltBeacon91 [chunk_id={new_wiki_cid}] [chunk_id=999999]"}}],
            )
        return 200, tool_reply(
            "Submit fresh wiki citation",
            [{"name": "submit", "args": {"answer": f"CobaltBeacon91 [chunk_id={new_wiki_cid}]"}}],
        )

    srv, state = start_wire_replay_server(chat_responder=_mid_episode_responder)
    try:
        qa_cfg = replace(cfg, base_url=state["base_url"], qa_model="openai/mock-qa")

        async def _run() -> None:
            async with _open_qa_runtime(qa_cfg, lm=create_lm(qa_cfg)) as rt:
                initial_idx = get_retrieval_index(rt)
                core_cid = next(
                    int(initial_idx.chunk_ids[i])
                    for i in range(initial_idx.size)
                    if initial_idx.rel_path_at(i) == "core.md"
                )
                episode_state["rt"] = rt
                episode_state["loop"] = asyncio.get_running_loop()
                episode_state["core_cid"] = core_cid
                episode_state["initial_idx"] = initial_idx

                res = await aask_runtime(rt, "What is CobaltBeacon91?")
                synced_cid = int(episode_state["synced_wiki_cid"])
                assert synced_cid > 0
                assert res.answer == f"CobaltBeacon91 [chunk_id={synced_cid}]"
                assert len(res.passages) == 1
                assert res.passages[0].pointer.chunk_id == synced_cid
                assert res.passages[0].pointer.rel_posix_path == "wiki:mid-episode-card.md"
                assert not res.passages[0].stale_on_disk
                assert "CobaltBeacon91 synthesis confirmed from Core." in res.passages[0].text

                episode_state["cite_phantom"] = True
                with pytest.raises(YawRuntimeError) as exc_phantom:
                    await aask_runtime(rt, "What is CobaltBeacon91?")
                assert exc_phantom.value.code == "MODEL_ERROR"
                assert "999999" in str(exc_phantom.value)

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_aask_runtime_caches_stateless_react_and_parses_artifact_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.qa as yqa

    def _chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tool_msgs = [m for m in req.get("messages", []) if m.get("role") == "tool"]
        if not tool_msgs:
            return 200, tool_reply("Grep", [{"name": "lexical_grep", "args": {"query": "CobaltBeacon91", "top_k": 5}}])
        m = _CID_IN_PROMPT_RE.search(str(tool_msgs[-1].get("content", "")))
        assert m is not None
        cid = int(m.group(1))
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"CobaltBeacon91 [chunk_id={cid}]"}}])

    srv, state = start_wire_replay_server(chat_responder=_chat)
    try:
        artifact = tmp_path / "compiled_qa.json"
        cfg = _make_cfg(
            tmp_path,
            base_url=state["base_url"],
            compiled_program_path=artifact,
        )
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "beacon.md").write_text("# Cobalt\nCobaltBeacon91 telemetry anchor.\n", encoding="utf-8")

        # Verify build_qa_agent uses load_state(json.loads(...)) once rather than ReAct.load()
        load_called = False
        orig_load = dspy.ReAct.load

        def _forbid_load(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal load_called
            load_called = True
            return orig_load(self, *args, **kwargs)

        monkeypatch.setattr(dspy.ReAct, "load", _forbid_load)

        build_calls = 0
        orig_build = yqa.build_qa_agent

        def _spy_build(*args: Any, **kwargs: Any) -> Any:
            nonlocal build_calls
            build_calls += 1
            return orig_build(*args, **kwargs)

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
            ) as rt:
                seed_agent = orig_build(
                    make_qa_tools(rt, allow_scout=True, _admitted=True), max_iters=cfg.react_max_iters
                )
                artifact.write_text(json.dumps(seed_agent.dump_state()), encoding="utf-8")

                monkeypatch.setattr(yqa, "build_qa_agent", _spy_build)
                res1 = await aask_runtime(rt, "What is CobaltBeacon91?")
                assert "CobaltBeacon91" in res1.answer
                assert load_called is False
                assert build_calls == 1
                assert len(rt.qa_agents) == 1
                first_agent = next(iter(rt.qa_agents.values()))

                res2 = await aask_runtime(rt, "What is CobaltBeacon91?")
                assert "CobaltBeacon91" in res2.answer
                assert build_calls == 1
                assert next(iter(rt.qa_agents.values())) is first_agent

                # Modifying compiled artifact invalidates the stat-based cache entry
                payload = json.loads(artifact.read_text(encoding="utf-8"))
                payload["_cache_bump"] = 1
                artifact.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                res3 = await aask_runtime(rt, "What is CobaltBeacon91?")
                assert "CobaltBeacon91" in res3.answer
                assert build_calls == 2
                assert len(rt.qa_agents) == 2

                # Explicit missing artifact and stat OSError must fail fast rather than silently degrading
                with pytest.raises(YawRuntimeError) as exc_missing:
                    await aask_runtime(rt, "What is CobaltBeacon91?", artifact_path=tmp_path / "missing.json")
                assert exc_missing.value.code == "CONSISTENCY_ERROR"

                orig_stat = Path.stat

                def _fail_artifact_stat(self_path: Path, *args: Any, **kwargs: Any) -> Any:
                    if self_path == artifact:
                        raise PermissionError("denied")
                    return orig_stat(self_path, *args, **kwargs)

                monkeypatch.setattr(Path, "stat", _fail_artifact_stat)
                with pytest.raises(YawRuntimeError) as exc_perm:
                    await aask_runtime(rt, "What is CobaltBeacon91?")
                assert exc_perm.value.code == "CONSISTENCY_ERROR"

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_concurrent_aask_runtime_isolates_cached_tool_sessions(tmp_path: Path) -> None:
    cid_by_doc: dict[str, int] = {}
    turn1_barrier = threading.Barrier(2, timeout=5.0)

    def _chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = req.get("messages", [])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        user_blob = json.dumps([m for m in msgs if m.get("role") == "user"])
        is_alpha = "AlphaQueryAnchor" in user_blob
        query_term = "AlphaFiller" if is_alpha else "BetaFiller"
        target_cid = cid_by_doc["alpha_leaf.md"] if is_alpha else cid_by_doc["beta_leaf.md"]
        if len(tool_msgs) == 0:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": query_term, "top_k": 5}}])
        if len(tool_msgs) == 1:
            turn1_barrier.wait()
            return 200, tool_reply("Read", [{"name": "read_chunk", "args": {"chunk_id": target_cid}}])
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Done [chunk_id={target_cid}]"}}])

    srv, state = start_wire_replay_server(chat_responder=_chat)
    try:
        cfg = _make_cfg(tmp_path, base_url=state["base_url"])
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        for i in range(6):
            (cfg.corpus_root / f"alpha_filler_{i}.md").write_text(
                f"# Alpha Filler {i}\nAlphaFiller topic entry {i}.\n", encoding="utf-8"
            )
            (cfg.corpus_root / f"beta_filler_{i}.md").write_text(
                f"# Beta Filler {i}\nBetaFiller topic entry {i}.\n", encoding="utf-8"
            )
        (cfg.corpus_root / "alpha_leaf.md").write_text(
            "# Alpha Leaf\nDistinctUnrelatedLeafOmega details.\n", encoding="utf-8"
        )
        (cfg.corpus_root / "beta_leaf.md").write_text(
            "# Beta Leaf\nDistinctUnrelatedLeafSigma details.\n", encoding="utf-8"
        )

        async def _run() -> None:
            async with runtime_lifespan(
                cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg), enable_scout=False
            ) as rt:
                rt.async_lm_sem = asyncio.Semaphore(2)
                idx = get_retrieval_index(rt)
                for name in ("alpha_leaf.md", "beta_leaf.md"):
                    cid_by_doc[name] = next(
                        int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == name
                    )

                await asyncio.gather(
                    aask_runtime(rt, "AlphaQueryAnchor", allow_scout=True),
                    aask_runtime(rt, "BetaQueryAnchor", allow_scout=True),
                )
                assert len(rt.qa_agents) == 1
                assert len(rt.nav_recent_recalls) == 2
                harvested_by_q = {q: cids for q, _, cids in rt.nav_harvested}
                assert "AlphaFiller" in harvested_by_q and "BetaFiller" in harvested_by_q
                assert cid_by_doc["alpha_leaf.md"] in harvested_by_q["AlphaFiller"]
                assert cid_by_doc["beta_leaf.md"] not in harvested_by_q["AlphaFiller"]
                assert cid_by_doc["beta_leaf.md"] in harvested_by_q["BetaFiller"]
                assert cid_by_doc["alpha_leaf.md"] not in harvested_by_q["BetaFiller"]

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
