"""Tests for QA citation grounding, abstention enforcement, native tools, and error boundaries."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import threading
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
from dspy.utils.exceptions import LMServerError

from tests.qa.qa_helpers import (
    ask_sync as _ask_sync,
)
from tests.qa.qa_helpers import (
    assert_wire_qa_error as _assert_wire_qa_error,
)
from tests.qa.qa_helpers import (
    make_cfg as _make_cfg,
)
from tests.qa.qa_helpers import (
    open_qa_runtime as _open_qa_runtime,
)
from tests.qa.qa_helpers import (
    populate_qa_corpus as _populate_qa_corpus,
)
from tests.qa.qa_helpers import (
    wire_qa_server as _wire_qa_server,
)
from tests.qa.qa_helpers import (
    xml_tool_reply as _xml_tool_reply,
)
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
    is_abstain_reply,
    make_qa_tools,
)
from yaw.qa import ask_question as run_qa
from yaw.retrieval import (
    empty_retrieval_index,
)
from yaw.runtime import (
    MAX_RECALL_TOP_K,
    get_retrieval_index,
)
from yaw.wiki import create_lm

_CID_IN_PROMPT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def test_qa_delegation_ast_and_empty_index_tool_boundaries(tmp_path: Path) -> None:
    qa_src = (Path(__file__).resolve().parents[2] / "yaw" / "qa.py").read_text(encoding="utf-8")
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
    with _wire_qa_server(responder) as (_, state):
        cfg = YawConfig(workspace_root=tmp_path, base_url=state["base_url"])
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

    with _wire_qa_server(responder) as (_, state):
        cfg = YawConfig(workspace_root=tmp_path, base_url=state["base_url"])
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


def test_forced_submit_citations_and_semaphore_serialization(qa_readonly_cfg: YawConfig) -> None:
    def forced_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        if turn_idx == 0:
            return 200, _xml_tool_reply(
                "Retrieve passages first",
                [{"name": "lexical_grep", "args": {"query": "XylophoneZither", "top_k": 4}}],
            )
        cids = [int(m) for m in _CID_IN_PROMPT_RE.findall(json.dumps(payload.get("messages", [])))]
        assert cids
        cites = " ".join(f"[chunk_id={c}]" for c in dict.fromkeys(cids))
        return 200, _xml_tool_reply(
            "Submit concise grounded answer",
            [{"name": "submit", "args": {"answer": f"XylophoneZither {cites}"}}],
        )

    def quick_submit(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        _ = (turn_idx, payload)
        return 200, _xml_tool_reply(
            "Direct insufficient answer",
            [{"name": "submit", "args": {"answer": "Insufficient references in corpus"}}],
        )

    with (
        _wire_qa_server(forced_responder) as (lm1, _),
        _wire_qa_server(quick_submit, chat_delay_s=0.04) as (lm2, state2),
    ):

        async def _run() -> list[QAResult]:
            async with _open_qa_runtime(qa_readonly_cfg, lm=lm1) as rt:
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
                assert res.latency_ms > 0.0
                assert 1 <= len(res.passages) <= 2
                assert any("XylophoneZither" in c.text for c in res.passages)

                rt.lm = lm2
                return await asyncio.gather(*(aask_runtime(rt, f"Question {i}?") for i in range(4)))

        results = asyncio.run(_run())

    assert len(results) == 4
    assert all(r.citations == () and r.latency_ms > 0.0 for r in results)
    assert state2["chat_peak"] == 1


def test_ask_question_rejects_uncited_answers_and_enforces_exact_abstention(qa_readonly_cfg: YawConfig) -> None:
    assert is_abstain_reply(ABSTAIN_REPLY)
    assert is_abstain_reply(f"  {ABSTAIN_REPLY.swapcase()}.!  ")
    assert is_abstain_reply(f"{ABSTAIN_REPLY} [chunk_id=12]")
    assert not is_abstain_reply(f"{ABSTAIN_REPLY} because of missing data")
    assert not is_abstain_reply(f"{ABSTAIN_REPLY}. Extra text [chunk_id=12]")

    reply_mode = {"answer": ""}

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        msgs = payload.get("messages", [])
        if not any(m.get("role") == "tool" for m in msgs):
            return 200, _xml_tool_reply(
                "Retrieve passages first",
                [{"name": "lexical_grep", "args": {"query": "XylophoneZither", "top_k": 2}}],
            )
        cids = [int(m) for m in _CID_IN_PROMPT_RE.findall(json.dumps(msgs))]
        assert cids
        ans = reply_mode["answer"].replace("{cid}", str(cids[0]))
        return 200, _xml_tool_reply("Submit reply", [{"name": "submit", "args": {"answer": ans}}])

    with _wire_qa_server(_responder) as (lm, _):

        async def _run() -> None:
            async with _open_qa_runtime(qa_readonly_cfg, lm=lm) as rt:
                agent = build_qa_agent(make_qa_tools(rt, allow_scout=False), max_iters=2)
                sem = threading.Semaphore(1)

                # (a) Uncited non-abstaining answer must fail fast even with seen passages
                reply_mode["answer"] = "XylophoneZither"
                with pytest.raises(YawRuntimeError, match="must cite at least one") as exc_uncited:
                    await asyncio.to_thread(_ask_sync, agent, "What instrument?", rt=rt, lm=lm, lm_sem=sem)
                assert exc_uncited.value.code == "MODEL_ERROR"

                # (b) ABSTAIN_REPLY prefix with extra uncited text is NOT abstention -> MODEL_ERROR
                reply_mode["answer"] = f"{ABSTAIN_REPLY} extra detail"
                with pytest.raises(YawRuntimeError, match="must cite at least one") as exc_prefix:
                    await asyncio.to_thread(_ask_sync, agent, "What instrument?", rt=rt, lm=lm, lm_sem=sem)
                assert exc_prefix.value.code == "MODEL_ERROR"

                # (b2) ABSTAIN_REPLY prefix with extra cited text is NOT abstention -> keeps text & citations
                reply_mode["answer"] = f"{ABSTAIN_REPLY}. Extra evidence [chunk_id={{cid}}]"
                res_prefixed = await asyncio.to_thread(_ask_sync, agent, "What instrument?", rt=rt, lm=lm, lm_sem=sem)
                assert res_prefixed.answer == reply_mode["answer"].replace(
                    "{cid}", str(res_prefixed.passages[0].pointer.chunk_id)
                )
                assert len(res_prefixed.passages) == 1
                assert res_prefixed.latency_ms > 0.0

        asyncio.run(_run())


def _open_populated_qa_cfg(tmp_path: Path) -> YawConfig:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    _populate_qa_corpus(cfg.corpus_root)
    return cfg


def test_ask_question_rejects_invalid_inputs_empty_index_and_bad_citations(qa_readonly_cfg: YawConfig) -> None:
    async def _run() -> None:
        async with _open_qa_runtime(qa_readonly_cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            agent = build_qa_agent(make_qa_tools(rt), max_iters=2)

            with _wire_qa_server(
                lambda _i, _p: (
                    200,
                    _xml_tool_reply("Unused", [{"name": "submit", "args": {"answer": "unused"}}]),
                )
            ) as (lm_unused, state_unused):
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

            await _assert_wire_qa_error(
                rt,
                agent,
                "Who commanded?",
                lambda _i, _p: (
                    200,
                    _xml_tool_reply("Invent id", [{"name": "submit", "args": {"answer": "Claim [chunk_id=777777]"}}]),
                ),
                "MODEL_ERROR",
            )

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

            await _assert_wire_qa_error(rt, agent, "Test ungrounded real id", hallucinated_real_id, "MODEL_ERROR")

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

            await _assert_wire_qa_error(
                rt, agent, "Test comma-joined ungrounded citation", mixed_comma_citation, "MODEL_ERROR"
            )

    asyncio.run(_run())


def test_ask_question_rejects_blank_malformed_and_mid_episode_stale_evidence(tmp_path: Path) -> None:
    cfg = _open_populated_qa_cfg(tmp_path)

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            agent = build_qa_agent(make_qa_tools(rt), max_iters=2)

            await _assert_wire_qa_error(
                rt,
                agent,
                "Empty answer test?",
                lambda _i, _p: (200, _xml_tool_reply("Empty", [{"name": "submit", "args": {"answer": "   "}}])),
                "MODEL_ERROR",
            )
            await _assert_wire_qa_error(
                rt,
                agent,
                "Malformed output test?",
                lambda _i, _p: (200, "not valid xml or json at all"),
                "MODEL_ERROR",
            )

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

            await _assert_wire_qa_error(rt, agent, "Who commanded Apollo 11?", stale_responder, "CONSISTENCY_ERROR")

    asyncio.run(_run())


def test_ask_question_native_tool_errors_forced_submit_and_server_500(qa_readonly_cfg: YawConfig) -> None:
    async def _run() -> None:
        async with _open_qa_runtime(qa_readonly_cfg, lm=None) as rt:
            tools = make_qa_tools(rt)
            agent = build_qa_agent(tools, max_iters=2)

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

            with _wire_qa_server(invalid_tool_then_submit) as (lm_err, _):

                def _run_react_err() -> Any:
                    with dspy.context(lm=lm_err):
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

            await _assert_wire_qa_error(rt, forced_agent, "Who commanded Apollo 11?", forced_non_submit, "MODEL_ERROR")

            class _BadTerminationModule(dspy.Module):
                def forward(self, question: str) -> dspy.Prediction:
                    _ = question
                    return dspy.Prediction(answer="Armstrong", termination_reason="max_iters")

            with pytest.raises(YawRuntimeError) as exc_term:
                await asyncio.to_thread(run_qa, "Who commanded Apollo 11?", rt=rt, agent=_BadTerminationModule())
            assert exc_term.value.code == "MODEL_ERROR"

            with _wire_qa_server(lambda _i, _p: (500, "backend exploded")) as (lm_500, _), pytest.raises(LMServerError):
                await asyncio.to_thread(
                    _ask_sync,
                    agent,
                    "Server down test?",
                    rt=rt,
                    lm=lm_500,
                    lm_sem=threading.Semaphore(1),
                )

    asyncio.run(_run())


def test_inline_citation_extract_and_strip_handles_multi_id_and_preserves_brackets() -> None:
    sample = "Phoolwari [chunk_id=10, chunk_id=20] beats Foo [chunk_id=10, 30; chunk_id=40] [note]."
    assert extract_inline_chunk_ids(sample) == [10, 20, 30, 40]
    assert extract_inline_chunk_ids("Plain [chunk_id=7]") == [7]
    assert strip_inline_citations("Phoolwari [chunk_id=1, chunk_id=2].") == "Phoolwari."
    assert strip_inline_citations("Bar [note] [chunk_id=1, 2; chunk_id=3] , ok !") == "Bar [note], ok!"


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
