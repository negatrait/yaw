"""Unmocked integration tests for L4 yaw/qa.py delegation over L3 YawRuntime, grounding, and error boundaries."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import re
import threading
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast, override

import dspy
import numpy as np
import pytest
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import LMServerError

from tests.wire_replay import make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import (
    EmbedFn,
    QAResult,
    YawConfig,
    YawRuntimeError,
    extract_inline_chunk_ids,
    strip_inline_citations,
)
from yaw.qa import (
    ABSTAIN_REPLY,
    aask_runtime,
    build_qa_agent,
    collect_tool_history,
    make_qa_tools,
)
from yaw.qa import ask_question as run_qa
from yaw.retrieval import (
    build_recall_payload,
    empty_retrieval_index,
    format_recall_text,
    hydrate_ranked_passages,
    open_readonly_db,
    search_index,
)
from yaw.runtime import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    arecall_payload,
    get_retrieval_index,
    runtime_lifespan,
)
from yaw.wiki import WikiCardSource, create_lm, write_wiki_card

_CID_IN_PROMPT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def _make_cfg(root: Path, **overrides: Any) -> YawConfig:
    defaults: dict[str, Any] = {
        "chunk_size": 1500,
        "chunk_overlap": 0,
        "min_chunk_size": 20,
        "queue_maxsize": 32,
    }
    defaults.update(overrides)
    return make_test_config(root, **defaults)


def _populate_qa_corpus(corpus_root: Path, *, single_doc: bool = False) -> None:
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


def _make_loopback_lm(server: ThreadingHTTPServer) -> dspy.LM:
    return dspy.LM(
        model="openai/gemma-4-e4b",
        model_type="chat",
        api_base=f"http://127.0.0.1:{server.server_port}/v1",
        api_key="test",
        temperature=1.0,
        cache=False,
        num_retries=0,
    )


def _xml_tool_reply(thought: str, calls: list[dict[str, Any]]) -> str:
    return f"<next_thought>{thought}</next_thought>\n<tool_calls>{json.dumps({'tool_calls': calls})}</tool_calls>"


@contextlib.asynccontextmanager
async def _open_qa_runtime(
    cfg: YawConfig,
    *,
    live: bool = False,
    embed_fn: EmbedFn | None = None,
    lm: dspy.LM | None = None,
) -> AsyncGenerator[YawRuntime]:
    fn = embed_fn or (lambda ts: topic_embed(ts, dim=64))
    async with runtime_lifespan(cfg, live=live, wait_for_ready=True, embed_fn=fn, lm=lm) as rt:
        yield rt


def _run_on_worker[T](fn: Callable[[], T]) -> T:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn).result()


def _ask_sync(
    agent: dspy.Module, question: str, *, rt: YawRuntime, lm: dspy.LM, lm_sem: threading.Semaphore, **kw: Any
) -> QAResult:
    with lm_sem, dspy.context(lm=lm):
        return run_qa(question, rt=rt, agent=agent, **kw)


def test_qa_delegation_ast_and_empty_index_tool_boundaries(tmp_path: Path) -> None:
    qa_src = (Path(__file__).resolve().parent.parent / "yaw" / "qa.py").read_text(encoding="utf-8")
    tree = ast.parse(qa_src)
    imported_names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    for forbidden in (
        "search_index",
        "lexical_search",
        "expand_citation_neighbors",
        "hydrate_ranked_passages",
        "create_lm",
    ):
        assert forbidden not in imported_names
    assert MAX_RECALL_TOP_K == 20
    assert ABSTAIN_REPLY == "Insufficient references in corpus"

    def _dummy_tool(query: str) -> str:
        return query

    with pytest.raises(YawRuntimeError, match="max_iters") as exc_bad_iters:
        build_qa_agent([_dummy_tool], max_iters=0)
    assert exc_bad_iters.value.code == "INVALID_INPUT"

    agent = build_qa_agent([_dummy_tool], artifact_path=tmp_path / "missing_artifact.json")
    assert type(agent) is dspy.ReAct
    assert agent.max_iters == 6
    assert set(agent.tools) == {"_dummy_tool", "submit"}
    assert EmbedFn is not None

    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            search_fn, grep_fn, _, _ = (t.func for t in make_qa_tools(rt))
            assert await asyncio.to_thread(search_fn, "orbital booster") == "No matching passages found."
            assert await asyncio.to_thread(grep_fn, "orbital") == "No matching passages found."

    asyncio.run(_run())


def test_local_alias_uses_native_tools_and_saved_lm_cannot_override_deployment(tmp_path: Path) -> None:
    calls_seen: list[str] = []

    def search_passages(query: str) -> str:
        """Find evidence in the test corpus."""
        calls_seen.append(query)
        return "NATIVE-TOOLS-OK"

    def responder(turn: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert {tool["function"]["name"] for tool in payload["tools"]} == {"search_passages", "submit"}
        assert "max_tokens" not in payload and "max_completion_tokens" not in payload
        if turn == 0:
            name, args = "search_passages", {"query": "protocol evidence"}
        else:
            assert any(
                msg.get("role") == "tool" and "NATIVE-TOOLS-OK" in str(msg.get("content"))
                for msg in payload["messages"]
            )
            name, args = "submit", {"answer": "NATIVE-TOOLS-OK"}
        return 200, {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"native_{turn}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }

    saved = tmp_path / "compiled.json"
    old = build_qa_agent([search_passages])
    old.set_lm(dspy.LM("openai/obsolete-alias", api_base="http://127.0.0.1:1/v1", max_tokens=11))
    old.save(str(saved))
    srv, state = start_wire_replay_server(chat_responder=responder)
    try:
        cfg = YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        lm = create_lm(cfg)
        assert lm.supports_function_calling
        agent = build_qa_agent([search_passages], artifact_path=saved)
        assert agent.react.lm is None
        with dspy.context(lm=lm):
            prediction = agent(question="Find protocol evidence.")
        assert prediction.answer == "NATIVE-TOOLS-OK"
        assert prediction.termination_reason == "submit"
        assert calls_seen == ["protocol evidence"]
        requests = state["chat_requests"]
        assert len(requests) == 2
        assert all(request["model"] == cfg.qa_model for request in requests)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("max_iters", [1, 2])
def test_native_react_requires_a_tool_instead_of_allowing_prose_completion(tmp_path: Path, max_iters: int) -> None:
    executed: list[str] = []

    def read_evidence() -> str:
        """Read evidence needed to answer the question."""
        executed.append("read")
        return "The evidence token is NATIVE-TOOLS-OK."

    def responder(turn: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        choice = payload.get("tool_choice", "auto")
        if choice == "auto":
            return 200, "I have gathered sufficient information to answer the question."
        has_evidence = any(message["role"] == "tool" for message in payload["messages"])
        if choice == "required" and not has_evidence:
            name, args = "read_evidence", {}
        else:
            name, args = "submit", {"answer": "NATIVE-TOOLS-OK"}
        return 200, {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"required_{turn}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }

    srv, state = start_wire_replay_server(chat_responder=responder)
    try:
        cfg = YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        lm = create_lm(cfg)
        agent = build_qa_agent([read_evidence], max_iters=max_iters)
        agent.react.update_config(tool_choice="auto")
        path = tmp_path / "permissive.json"
        agent.save(str(path))
        agent = build_qa_agent([read_evidence], max_iters=max_iters, artifact_path=path)
        with dspy.context(lm=lm):
            prediction = agent(question="Read the evidence and report its token.")
        assert prediction.termination_reason == ("submit" if max_iters == 2 else "forced_submit")
        assert prediction.answer == "NATIVE-TOOLS-OK"
        assert executed == ["read"]
        requests = state["chat_requests"]
        assert len(requests) == 2
        assert requests[0]["tool_choice"] == "required"
        assert requests[1]["tool_choice"] == (
            "required" if max_iters == 2 else {"type": "function", "function": {"name": "submit"}}
        )
    finally:
        srv.shutdown()
        srv.server_close()


def test_qa_tools_contracts_caps_and_maxp_pooling(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "main")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    _populate_qa_corpus(cfg.corpus_root)
    embed_calls: list[list[str]] = []

    def tracked_embed(texts: list[str]) -> Any:
        embed_calls.append(list(texts))
        return topic_embed(texts, dim=64)

    async def _run_main() -> None:
        async with _open_qa_runtime(cfg, embed_fn=tracked_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            assert idx.size >= 10
            search_passages, lexical_grep, expand_neighbors, read_chunk = (
                t.func for t in make_qa_tools(rt, allow_scout=False)
            )

            def _exercise_tools() -> None:
                for bad_q in ("", "   "):
                    with pytest.raises(ValueError, match="query"):
                        search_passages(bad_q)
                    with pytest.raises(ValueError, match="query"):
                        lexical_grep(bad_q)
                calls_before = len(embed_calls)

                booster_out = search_passages("orbital booster", top_k=2)
                assert 1 <= len(embed_calls) - calls_before <= 2
                assert "certainty: log_bf=" in booster_out
                assert "multi.json" in booster_out
                assert len(set(_CID_IN_PROMPT_RE.findall(booster_out))) == 2

                for bad_k in (0, -1, 21, True):
                    with pytest.raises(ValueError, match="top_k"):
                        search_passages("WapakonetaArchiveAlpha", top_k=bad_k)
                    with pytest.raises(ValueError, match="top_k"):
                        lexical_grep("WapakonetaArchiveAlpha", top_k=bad_k)

                alpha_search = search_passages("WapakonetaArchiveAlpha", top_k=1)
                assert len(_CID_IN_PROMPT_RE.findall(alpha_search)) == 1
                assert "[... cropped ...]" not in alpha_search

                calls_before_grep = len(embed_calls)
                assert lexical_grep("DefinitelyAbsentTokenZeta999", top_k=5) == "No matching passages found."
                grep_hit = lexical_grep("XylophoneZither", top_k=5)
                assert len(embed_calls) == calls_before_grep
                assert "bridge.md" in grep_hit and "XylophoneZither" in grep_hit

                with pytest.raises(ValueError, match="top_k"):
                    lexical_grep("WapakonetaArchiveAlpha", top_k=99)
                grep_long = lexical_grep("WapakonetaArchiveAlpha", top_k=MAX_RECALL_TOP_K)
                assert len(embed_calls) == calls_before_grep
                assert "[... cropped ...]" not in grep_long
                assert len(_CID_IN_PROMPT_RE.findall(grep_long)) >= 1

                bridge_di = idx.distinct_paths.index("bridge.md")
                bridge_cids = [int(idx.chunk_ids[i]) for i in np.flatnonzero(idx.path_idx == bridge_di)]
                assert len(bridge_cids) >= 2
                long_cid = int(_CID_IN_PROMPT_RE.findall(grep_long)[0])

                with pytest.raises(ValueError, match="999999"):
                    expand_neighbors(999999)
                with pytest.raises(ValueError, match="chunk_id"):
                    expand_neighbors(cast(Any, True))
                for bad_k in (0, 21, True):
                    with pytest.raises(ValueError, match="top_k"):
                        expand_neighbors(long_cid, top_k=bad_k)
                nbr_out = expand_neighbors(long_cid, top_k=3)
                assert "[... cropped ...]" not in nbr_out
                nbr_cids = [int(x) for x in _CID_IN_PROMPT_RE.findall(nbr_out)]
                assert long_cid not in nbr_cids
                assert any(cid in nbr_cids for cid in bridge_cids if cid != long_cid)

                with pytest.raises(ValueError, match="chunk_id"):
                    read_chunk(-1)
                with pytest.raises(ValueError, match="999999"):
                    read_chunk(999999)
                with pytest.raises(ValueError, match="chunk_id"):
                    read_chunk(cast(Any, True))
                chunk_plain = read_chunk(long_cid)
                assert f"[chunk_id={long_cid}]" in chunk_plain and "score=1.000:" in chunk_plain

            await asyncio.to_thread(_exercise_tools)
            expected_payload = await arecall_payload(rt, "orbital booster", top_k=2, allow_scout=False)
            assert (await asyncio.to_thread(search_passages, "orbital booster", top_k=2)) == format_recall_text(
                expected_payload
            )

    asyncio.run(_run_main())

    # Solo 1-chunk RetrievalIndex returns No matching passages on expand_neighbors
    solo_cfg = _make_cfg(tmp_path / "solo")
    assert solo_cfg.corpus_root is not None
    _populate_qa_corpus(solo_cfg.corpus_root, single_doc=True)

    async def _run_solo() -> None:
        async with _open_qa_runtime(solo_cfg, lm=None) as s_rt:
            s_idx = get_retrieval_index(s_rt)
            assert s_idx.size == 1
            solo_tools = make_qa_tools(s_rt)
            assert (
                await asyncio.to_thread(solo_tools[2], chunk_id=int(s_idx.chunk_ids[0]))
                == "No matching passages found."
            )
            with pytest.raises(ValueError, match="top_k"):
                await asyncio.to_thread(solo_tools[2], chunk_id=int(s_idx.chunk_ids[0]), top_k=0)

    asyncio.run(_run_solo())

    # Verify top_k > 10 up to MAX_RECALL_TOP_K (20) is honored without clamping to 10
    many_cfg = _make_cfg(tmp_path / "many")
    assert many_cfg.corpus_root is not None
    many_cfg.corpus_root.mkdir(parents=True)
    for i in range(13):
        (many_cfg.corpus_root / f"doc_{i:02d}.md").write_text(
            f"# ManyDoc {i}\nSharedManyToken document body number {i}.\n",
            encoding="utf-8",
        )

    async def _run_many() -> None:
        async with _open_qa_runtime(many_cfg, lm=None) as m_rt:
            m_idx = get_retrieval_index(m_rt)
            m_search, m_grep, m_expand, _ = make_qa_tools(m_rt)

            def _check_12() -> None:
                assert len(_CID_IN_PROMPT_RE.findall(m_search(query="SharedManyToken", top_k=12))) == 12
                assert len(_CID_IN_PROMPT_RE.findall(m_grep(query="SharedManyToken", top_k=12))) == 12
                assert len(_CID_IN_PROMPT_RE.findall(m_expand(chunk_id=int(m_idx.chunk_ids[0]), top_k=12))) == 12

            await asyncio.to_thread(_check_12)

    asyncio.run(_run_many())


def test_ask_question_multihop_submit_and_zero_db_writes(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    _populate_qa_corpus(cfg.corpus_root)
    observed_cids: list[int] = []

    def responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        prompt_blob = json.dumps(payload.get("messages", []))
        for raw_cid in _CID_IN_PROMPT_RE.findall(prompt_blob):
            cid = int(raw_cid)
            if cid not in observed_cids:
                observed_cids.append(cid)
        if turn_idx == 0:
            return 200, _xml_tool_reply(
                "Search Apollo mission and grep unique instrument",
                [
                    {"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 3}},
                    {"name": "lexical_grep", "args": {"query": "XylophoneZither", "top_k": 2}},
                ],
            )
        if turn_idx == 1:
            seed_cid = observed_cids[0]
            return 200, _xml_tool_reply(
                "Expand neighbors and read sibling context",
                [
                    {"name": "expand_neighbors", "args": {"chunk_id": seed_cid, "top_k": 2}},
                    {"name": "read_chunk", "args": {"chunk_id": seed_cid}},
                ],
            )
        c1, c2 = observed_cids[0], observed_cids[1]
        return 200, _xml_tool_reply(
            "Submit multi-hop grounded answer",
            [
                {
                    "name": "submit",
                    "args": {"answer": f"Neil Armstrong played XylophoneZither [chunk_id={c1}] [chunk_id={c2}]."},
                }
            ],
        )

    captured_preds: list[dspy.Prediction] = []

    class _CapturePred(BaseCallback):
        @override
        def on_module_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None) -> None:
            _ = (call_id, exception)
            if isinstance(outputs, dspy.Prediction) and hasattr(outputs, "answer") and hasattr(outputs, "history"):
                captured_preds.append(outputs)

    server, state = start_wire_replay_server(chat_responder=responder)
    try:
        lm = _make_loopback_lm(server)

        async def _run() -> QAResult:
            async with _open_qa_runtime(cfg, lm=lm) as rt:
                assert cfg.db_path is not None
                with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
                    ver_before = ro_conn.execute("PRAGMA data_version").fetchone()[0]
                with dspy.context(callbacks=[_CapturePred()]):
                    res = await aask_runtime(rt, "What unusual instrument did the Apollo 11 commander play?")
                with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
                    ver_after = ro_conn.execute("PRAGMA data_version").fetchone()[0]
                assert ver_before == ver_after
                return res

        res = asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()

    requests_seen = state["chat_requests"]
    assert len(captured_preds) == 1
    tool_results = [
        r
        for msg in captured_preds[0].history.messages
        if isinstance(msg, dict) and (tc := msg.get("tool_calls")) is not None
        for r in (getattr(getattr(tc, "tool_call_results", None), "tool_call_results", None) or ())
    ]
    assert len(tool_results) >= 5
    assert all(not getattr(r, "is_error", False) for r in tool_results)
    assert len(requests_seen) == 3
    assert all(req.get("temperature") == 1.0 for req in requests_seen)
    assert res.turns == 3
    assert len(res.passages) == 2
    assert {int(c.pointer.chunk_id) for c in res.passages} == set(observed_cids[:2])
    assert all(not c.stale_on_disk and c.text for c in res.passages)


def test_forced_submit_unannotated_citations_and_semaphore_serialization(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    _populate_qa_corpus(cfg.corpus_root)

    def forced_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        _ = payload
        if turn_idx == 0:
            return 200, _xml_tool_reply(
                "Retrieve passages first",
                [{"name": "lexical_grep", "args": {"query": "XylophoneZither", "top_k": 4}}],
            )
        return 200, _xml_tool_reply(
            "Submit concise unannotated answer",
            [{"name": "submit", "args": {"answer": "XylophoneZither"}}],
        )

    def quick_submit(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        _ = (turn_idx, payload)
        return 200, _xml_tool_reply(
            "Direct insufficient answer",
            [{"name": "submit", "args": {"answer": "Insufficient references in corpus"}}],
        )

    srv1, _ = start_wire_replay_server(chat_responder=forced_responder)
    srv2, state2 = start_wire_replay_server(chat_responder=quick_submit, chat_delay_s=0.04)
    try:
        lm1 = _make_loopback_lm(srv1)
        lm2 = _make_loopback_lm(srv2)

        async def _run() -> list[QAResult]:
            async with _open_qa_runtime(cfg, lm=lm1) as rt:
                tools = make_qa_tools(rt)
                agent_1 = build_qa_agent(tools, max_iters=1)

                def _call_forced() -> QAResult:
                    return _ask_sync(
                        agent_1,
                        "What instrument did he play?",
                        rt=rt,
                        lm=lm1,
                        lm_sem=threading.Semaphore(1),
                        max_citations=2,
                    )

                res = await asyncio.to_thread(_call_forced)
                assert res.turns == 2
                assert 1 <= len(res.passages) <= 2
                assert any("XylophoneZither" in c.text for c in res.passages)

                rt.lm = lm2
                return await asyncio.gather(*(aask_runtime(rt, f"Question {i}?") for i in range(4)))

        results = asyncio.run(_run())
    finally:
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()

    assert len(results) == 4
    assert all(r.citations == () for r in results)
    assert state2["chat_peak"] == 1


def test_ask_question_grounding_consistency_and_error_boundaries(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    _populate_qa_corpus(cfg.corpus_root)

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            tools = make_qa_tools(rt)
            agent = build_qa_agent(tools, max_iters=2)

            srv_unused, state_unused = start_wire_replay_server(
                chat_responder=lambda _i, _p: (
                    200,
                    _xml_tool_reply("Unused", [{"name": "submit", "args": {"answer": "unused"}}]),
                )
            )
            try:
                lm_unused = _make_loopback_lm(srv_unused)
                sem = threading.Semaphore(1)
                with pytest.raises(YawRuntimeError) as exc_blank:
                    await asyncio.to_thread(_ask_sync, agent, "   ", rt=rt, lm=lm_unused, lm_sem=sem)
                assert exc_blank.value.code == "INVALID_INPUT"

                with pytest.raises(YawRuntimeError) as exc_mc:
                    await asyncio.to_thread(
                        _ask_sync, agent, "Valid question?", rt=rt, lm=lm_unused, lm_sem=sem, max_citations=0
                    )
                assert exc_mc.value.code == "INVALID_INPUT"

                with pytest.raises(YawRuntimeError) as exc_empty:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Valid?",
                        rt=rt,
                        lm=lm_unused,
                        lm_sem=sem,
                        index_snapshot=empty_retrieval_index(),
                    )
                assert exc_empty.value.code == "EMPTY_INDEX"
                assert state_unused["chat_requests"] == []
            finally:
                srv_unused.shutdown()
                srv_unused.server_close()

            srv_bad_id, _ = start_wire_replay_server(
                chat_responder=lambda _i, _p: (
                    200,
                    _xml_tool_reply("Invent id", [{"name": "submit", "args": {"answer": "Claim [chunk_id=777777]"}}]),
                )
            )
            try:
                with pytest.raises(YawRuntimeError) as exc_bad_id:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Who commanded?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_bad_id),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_bad_id.value.code == "MODEL_ERROR"
            finally:
                srv_bad_id.shutdown()
                srv_bad_id.server_close()

            real_unseen_cid = int(idx.chunk_ids[0])

            def hallucinated_real_id(turn_idx: int, _p: dict[str, Any]) -> tuple[int, str]:
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        f"Thinking about [chunk_id={real_unseen_cid}] without reading it",
                        [{"name": "read_chunk", "args": {"chunk_id": 999999}}],
                    )
                return 200, _xml_tool_reply(
                    f"Still referencing unseen [chunk_id={real_unseen_cid}]",
                    [{"name": "submit", "args": {"answer": f"Grounded? [chunk_id={real_unseen_cid}]"}}],
                )

            srv_unseen, _ = start_wire_replay_server(chat_responder=hallucinated_real_id)
            try:
                with pytest.raises(YawRuntimeError) as exc_unseen:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Test ungrounded real id",
                        rt=rt,
                        lm=_make_loopback_lm(srv_unseen),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_unseen.value.code == "MODEL_ERROR"
            finally:
                srv_unseen.shutdown()
                srv_unseen.server_close()

            def mixed_comma_citation(turn_idx: int, _p: dict[str, Any]) -> tuple[int, str]:
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        "Read first", [{"name": "read_chunk", "args": {"chunk_id": real_unseen_cid}}]
                    )
                return 200, _xml_tool_reply(
                    "Cite seen and ungrounded id together",
                    [
                        {
                            "name": "submit",
                            "args": {"answer": f"Grounded [chunk_id={real_unseen_cid}, chunk_id=999999]."},
                        }
                    ],
                )

            srv_comma, _ = start_wire_replay_server(chat_responder=mixed_comma_citation)
            try:
                with pytest.raises(YawRuntimeError) as exc_comma:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Test comma-joined ungrounded citation",
                        rt=rt,
                        lm=_make_loopback_lm(srv_comma),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_comma.value.code == "MODEL_ERROR"
            finally:
                srv_comma.shutdown()
                srv_comma.server_close()

            srv_ws, _ = start_wire_replay_server(
                chat_responder=lambda _i, _p: (
                    200,
                    _xml_tool_reply("Empty", [{"name": "submit", "args": {"answer": "   "}}]),
                )
            )
            try:
                with pytest.raises(YawRuntimeError) as exc_ws:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Empty answer test?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_ws),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_ws.value.code == "MODEL_ERROR"
            finally:
                srv_ws.shutdown()
                srv_ws.server_close()

            srv_garbage, _ = start_wire_replay_server(
                chat_responder=lambda _i, _p: (200, "not valid xml or json at all")
            )
            try:
                with pytest.raises(YawRuntimeError) as exc_parse:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Malformed output test?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_garbage),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_parse.value.code == "MODEL_ERROR"
            finally:
                srv_garbage.shutdown()
                srv_garbage.server_close()

            alpha_di = idx.distinct_paths.index("alpha.md")
            alpha_cid = int(idx.chunk_ids[int(np.flatnonzero(idx.path_idx == alpha_di)[0])])
            assert cfg.corpus_root is not None
            corpus_root = cfg.corpus_root

            def stale_responder(turn_idx: int, _p: dict[str, Any]) -> tuple[int, str]:
                if turn_idx == 0:
                    return 200, _xml_tool_reply("Read alpha", [{"name": "read_chunk", "args": {"chunk_id": alpha_cid}}])
                (corpus_root / "alpha.md").write_text("# Mutated\nChanged after read!\n", encoding="utf-8")
                return 200, _xml_tool_reply(
                    "Cite alpha", [{"name": "submit", "args": {"answer": f"Armstrong [chunk_id={alpha_cid}]"}}]
                )

            srv_stale, _ = start_wire_replay_server(chat_responder=stale_responder)
            try:
                with pytest.raises(YawRuntimeError) as exc_stale:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Who commanded Apollo 11?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_stale),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_stale.value.code == "CONSISTENCY_ERROR"
            finally:
                srv_stale.shutdown()
                srv_stale.server_close()

            def invalid_tool_then_submit(turn_idx: int, _p: dict[str, Any]) -> tuple[int, str]:
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        "Invoke tools with invalid args",
                        [
                            {"name": "read_chunk", "args": {"chunk_id": 999999}},
                            {"name": "search_passages", "args": {"query": "", "top_k": 0}},
                        ],
                    )
                return 200, _xml_tool_reply(
                    "Submit after observing native tool errors",
                    [{"name": "submit", "args": {"answer": "Insufficient references in corpus"}}],
                )

            srv_react_err, _ = start_wire_replay_server(chat_responder=invalid_tool_then_submit)
            try:

                def _run_react_err() -> Any:
                    with dspy.context(lm=_make_loopback_lm(srv_react_err)):
                        return agent(question="Test native tool errors")

                pred_err = await asyncio.to_thread(_run_react_err)
                tool_results = [
                    res
                    for msg in pred_err.history.messages
                    if isinstance(msg, dict) and (tc := msg.get("tool_calls")) is not None
                    for res in (getattr(getattr(tc, "tool_call_results", None), "tool_call_results", None) or ())
                ]
                err_results = [r for r in tool_results if getattr(r, "is_error", False)]
                assert len(err_results) == 2
                assert all("[INVALID" not in str(getattr(r, "value", "")) for r in err_results)
                assert any("Unknown chunk_id=999999" in str(getattr(r, "value", "")) for r in err_results)
                assert any("non-empty string" in str(getattr(r, "value", "")) for r in err_results)
            finally:
                srv_react_err.shutdown()
                srv_react_err.server_close()

            forced_agent = build_qa_agent(tools, max_iters=1)

            def forced_non_submit(turn_idx: int, _payload: dict[str, Any]) -> tuple[int, str]:
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        "Search once",
                        [{"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 2}}],
                    )
                return 200, _xml_tool_reply(
                    "Refuse to submit",
                    [{"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 1}}],
                )

            srv_forced_err, _ = start_wire_replay_server(chat_responder=forced_non_submit)
            try:
                with pytest.raises(YawRuntimeError) as exc_forced_val:
                    await asyncio.to_thread(
                        _ask_sync,
                        forced_agent,
                        "Who commanded Apollo 11?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_forced_err),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_forced_val.value.code == "MODEL_ERROR"
            finally:
                srv_forced_err.shutdown()
                srv_forced_err.server_close()

            class _BadTerminationModule(dspy.Module):
                def forward(self, question: str) -> dspy.Prediction:
                    _ = question
                    return dspy.Prediction(answer="Armstrong", termination_reason="max_iters")

            with pytest.raises(YawRuntimeError) as exc_term:
                await asyncio.to_thread(run_qa, "Who commanded Apollo 11?", rt=rt, agent=_BadTerminationModule())
            assert exc_term.value.code == "MODEL_ERROR"

            srv_500, _ = start_wire_replay_server(chat_responder=lambda _i, _p: (500, "backend exploded"))
            try:
                with pytest.raises(LMServerError):
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Server down test?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_500),
                        lm_sem=threading.Semaphore(1),
                    )
            finally:
                srv_500.shutdown()
                srv_500.server_close()

    asyncio.run(_run())


def test_inline_citation_extract_and_strip_handles_multi_id_and_preserves_brackets() -> None:
    sample = "Phoolwari [chunk_id=10, chunk_id=20] beats Foo [chunk_id=10, 30; chunk_id=40] [note]."
    assert extract_inline_chunk_ids(sample) == [10, 20, 30, 40]
    assert extract_inline_chunk_ids("Plain [chunk_id=7]") == [7]
    assert strip_inline_citations("Phoolwari [chunk_id=1, chunk_id=2].") == "Phoolwari."
    assert strip_inline_citations("Bar [note] [chunk_id=1, 2; chunk_id=3] , ok !") == "Bar [note], ok!"


def test_qa_certainty_next_links_bare_ids_and_stale_marker_contracts(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "u4_qa")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    _populate_qa_corpus(cfg.corpus_root)
    corpus_root = cfg.corpus_root

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            tools = make_qa_tools(rt, allow_scout=False)
            agent = build_qa_agent(tools, max_iters=2)

            assert cfg.db_path is not None
            with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
                q_vec = topic_embed(["task: question answering | query: orbital booster"], dim=64)[0]
                slip_res = search_index(idx, q_vec, query_text="orbital booster", conn=conn, top_k=1, pool_k=50)
                slip_passages = hydrate_ranked_passages(idx, slip_res.ranked, corpus_root, conn=conn, top_k=1)

            slip_obs = format_recall_text(build_recall_payload(slip_passages, index=idx, search_result=slip_res))
            assert slip_obs.startswith("certainty: log_bf=") and "\nnext: " in slip_obs and "\nlinks: " in slip_obs
            seen_headers = {int(c) for c in _CID_IN_PROMPT_RE.findall(slip_obs)}
            next_cids = [int(n) for n in re.findall(r"(?:next:|,)\s*(\d+)\s+\"[^\"]+\"\s+\(", slip_obs)]
            link_cids = [
                int(m)
                for pair in re.findall(r'(?:links:|,)\s*(\d+)(?:->|~pmi\("[^"]*"\)~)(\d+)', slip_obs)
                for m in pair
            ]
            bare_only = [cid for cid in (*next_cids, *link_cids) if cid not in seen_headers]
            assert bare_only, f"Expected bare ID in next/links outside headers: {slip_obs}"
            history_msgs = [
                {
                    "tool_calls": {
                        "tool_calls": [{"id": "c1", "name": "recall"}],
                        "tool_call_results": [{"tool_call_id": "c1", "value": slip_obs}],
                    }
                }
            ]
            _, _, seen_map = collect_tool_history(dspy.Prediction(history=dspy.History(messages=history_msgs)))
            assert set(seen_map) == seen_headers

            extra_cid = next(int(c) for c in idx.chunk_ids if int(c) not in seen_headers and int(c) != bare_only[0])
            pmi_obs = format_recall_text(
                build_recall_payload(
                    slip_passages,
                    index=idx,
                    next_candidates=slip_res.next_candidates,
                    links=(
                        ("cite", next(iter(seen_headers)), bare_only[0], ""),
                        ("pmi", bare_only[0], extra_cid, "booster"),
                    ),
                )
            )
            assert f'~pmi("booster")~{extra_cid}' in pmi_obs
            pmi_msgs = [
                {
                    "tool_calls": {
                        "tool_calls": [{"id": "c2", "name": "recall"}],
                        "tool_call_results": [{"tool_call_id": "c2", "value": pmi_obs}],
                    }
                }
            ]
            _, _, pmi_seen = collect_tool_history(dspy.Prediction(history=dspy.History(messages=pmi_msgs)))
            assert set(pmi_seen) == seen_headers

            def slip_search(query: str, top_k: int = 1) -> str:
                """Return sparse slip output for bare-ID grounding boundary test."""
                _ = (query, top_k)
                return slip_obs

            slip_agent = build_qa_agent([slip_search], max_iters=2)

            def bare_id_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
                msgs = payload.get("messages", [])
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        "Search top 1", [{"name": "slip_search", "args": {"query": "orbital booster", "top_k": 1}}]
                    )
                tool_obs = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "tool")
                assert tool_obs == slip_obs
                return 200, _xml_tool_reply(
                    "Cite bare tail/link id",
                    [{"name": "submit", "args": {"answer": f"Fact [chunk_id={bare_only[0]}]"}}],
                )

            srv_bare, _ = start_wire_replay_server(chat_responder=bare_id_responder)
            try:
                with pytest.raises(YawRuntimeError) as exc_bare:
                    await asyncio.to_thread(
                        _ask_sync,
                        slip_agent,
                        "Which backup valve spec?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_bare),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_bare.value.code == "MODEL_ERROR"
            finally:
                srv_bare.shutdown()
                srv_bare.server_close()

            alpha_di = idx.distinct_paths.index("alpha.md")
            alpha_cid = int(idx.chunk_ids[int(np.flatnonzero(idx.path_idx == alpha_di)[0])])
            (corpus_root / "alpha.md").write_text("# Mutated\nChanged before search_passages!\n", encoding="utf-8")
            stale_obs: list[str] = []

            def stale_search_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
                msgs = payload.get("messages", [])
                if turn_idx == 0:
                    return 200, _xml_tool_reply(
                        "Search Apollo",
                        [{"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 2}}],
                    )
                tool_obs = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "tool")
                stale_obs.append(tool_obs)
                return 200, _xml_tool_reply(
                    "Cite stale header", [{"name": "submit", "args": {"answer": f"Armstrong [chunk_id={alpha_cid}]"}}]
                )

            srv_stale, _ = start_wire_replay_server(chat_responder=stale_search_responder)
            try:
                with pytest.raises(YawRuntimeError) as exc_stale:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Who commanded Apollo 11?",
                        rt=rt,
                        lm=_make_loopback_lm(srv_stale),
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_stale.value.code == "CONSISTENCY_ERROR"
            finally:
                srv_stale.shutdown()
                srv_stale.server_close()
            assert stale_obs
            assert re.search(
                rf"\[chunk_id={alpha_cid}\] \([^)]+\) score=[^:\n]+:\n\[STALE ON DISK\] alpha\.md", stale_obs[0]
            )

    asyncio.run(_run())


def test_build_qa_agent_rejects_mismatched_predictor_schema(tmp_path: Path) -> None:
    def _dummy_tool(query: str) -> str:
        return query

    rlm_like = tmp_path / "rlm_legacy.json"
    rlm_like.write_text(json.dumps({"generate_action": {"signature": {}}, "react": {}}), encoding="utf-8")
    with pytest.raises(YawRuntimeError, match="incompatible predictor schema") as exc_rlm:
        build_qa_agent([_dummy_tool], artifact_path=rlm_like)
    assert exc_rlm.value.code == "INVALID_INPUT"

    missing_react = tmp_path / "missing_react.json"
    missing_react.write_text(json.dumps({"predict": {}}), encoding="utf-8")
    with pytest.raises(YawRuntimeError, match="incompatible predictor schema") as exc_missing:
        build_qa_agent([_dummy_tool], artifact_path=missing_react)
    assert exc_missing.value.code == "INVALID_INPUT"

    non_dict = tmp_path / "list.json"
    non_dict.write_text(json.dumps(["react"]), encoding="utf-8")
    with pytest.raises(YawRuntimeError, match="incompatible predictor schema") as exc_list:
        build_qa_agent([_dummy_tool], artifact_path=non_dict)
    assert exc_list.value.code == "INVALID_INPUT"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(YawRuntimeError, match="Invalid compiled QA program JSON") as exc_bad:
        build_qa_agent([_dummy_tool], artifact_path=corrupt)
    assert exc_bad.value.code == "INVALID_INPUT"


def test_collect_tool_history_and_concurrent_qa_isolation(tmp_path: Path) -> None:
    pred_unhashable = dspy.Prediction(
        answer="Alpha [chunk_id=7]",
        items=[1, 2, {"nested": True}],
        history=dspy.History(
            messages=[
                {"role": "user", "content": "No tool calls here."},
                {"tool_calls": {"tool_calls": [{"id": "t-empty", "name": "lexical_grep"}], "tool_call_results": []}},
                {
                    "tool_calls": {
                        "tool_calls": [
                            {"id": "t-ok-1", "name": "search_passages"},
                            {"id": "t-err", "name": "read_chunk"},
                            {"id": "t-ok-2", "name": "search_passages"},
                        ],
                        "tool_call_results": [
                            {
                                "tool_call_id": "t-ok-1",
                                "value": (
                                    "[chunk_id=7] (doc.md:1-2) score=0.450:\nEvidence 1\n"
                                    "[chunk_id=9] (b.md:1-1) score=0.800:\nEvidence 2"
                                ),
                            },
                            {
                                "tool_call_id": "t-err",
                                "is_error": True,
                                "value": "[chunk_id=99] (err.md:1-1) score=1.000:\nError",
                            },
                            {
                                "tool_call_id": "t-ok-2",
                                "value": "[chunk_id=7] (doc.md:1-2) score=0.950:\nEvidence 1 stronger",
                            },
                        ],
                    }
                },
                {
                    "tool_calls": {
                        "tool_calls": [{"id": "t-submit", "name": "submit"}],
                        "tool_call_results": [{"tool_call_id": "t-submit", "value": {"answer": "Alpha [chunk_id=7]"}}],
                    }
                },
            ]
        ),
    )
    with pytest.raises(TypeError):
        hash(pred_unhashable)

    obs, call_count, seen = collect_tool_history(pred_unhashable)
    assert call_count == 4
    assert len(obs) == 2 and "Evidence 1" in obs[0] and "Error" not in "".join(obs)
    assert seen == {7: (0.95, 0), 9: (0.8, 1)}
    assert collect_tool_history(dspy.Prediction(answer="No history")) == ([], 0, {})

    cfg = _make_cfg(tmp_path / "mt")
    assert cfg.corpus_root is not None
    _populate_qa_corpus(cfg.corpus_root)

    def responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        msgs = payload.get("messages", [])
        cids = [int(m) for m in _CID_IN_PROMPT_RE.findall(json.dumps(msgs))]
        if not cids:
            q_text = json.dumps(msgs)
            q_arg = "bad" if "THREAD_0" in q_text else "Apollo 11 commander"
            calls = (
                [
                    {"name": "read_chunk", "args": {"chunk_id": 999999}},
                    {"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 1}},
                ]
                if q_arg == "bad"
                else [{"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 1}}]
            )
            return 200, _xml_tool_reply("Search", calls)
        return 200, _xml_tool_reply(
            "Submit", [{"name": "submit", "args": {"answer": f"Armstrong [chunk_id={cids[0]}]"}}]
        )

    outer_events: list[str] = []

    class _OuterCB(BaseCallback):
        @override
        def on_module_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None) -> None:
            _ = (call_id, exception)
            if isinstance(outputs, dspy.Prediction) and hasattr(outputs, "answer"):
                outer_events.append(str(outputs.answer))

    srv, _ = start_wire_replay_server(chat_responder=responder)
    try:
        lm = _make_loopback_lm(srv)

        async def _run_concurrent() -> list[QAResult]:
            async with _open_qa_runtime(cfg, lm=lm) as rt:
                tools = make_qa_tools(rt)
                mt_agent = build_qa_agent(tools, max_iters=3)

                def _run_one(i: int) -> QAResult:
                    with dspy.context(lm=lm, callbacks=[_OuterCB()]):
                        return run_qa(f"THREAD_{i}: Who commanded Apollo 11?", rt=rt, agent=mt_agent)

                def _pool_exec() -> list[QAResult]:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        return [f.result() for f in [pool.submit(_run_one, i) for i in range(4)]]

                return await asyncio.to_thread(_pool_exec)

        res_list = asyncio.run(_run_concurrent())
        assert len(res_list) == 4
        assert len(outer_events) == 4
        assert all("Armstrong" in r.answer for r in res_list)
    finally:
        srv.shutdown()
        srv.server_close()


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
