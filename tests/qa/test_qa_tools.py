"""Tests for QA tool budgets, max-P pooling, multihop retrieval, and concurrent tool history."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast, override

import dspy
import numpy as np
import pytest
from dspy.utils.callback import BaseCallback

from tests.qa.qa_helpers import (
    ask_sync as _ask_sync,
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
from tests.wire_replay import topic_embed
from yaw.core import (
    QAResult,
    YawConfig,
    YawRuntimeError,
)
from yaw.qa import (
    QASignature,
    aask_runtime,
    build_qa_agent,
    collect_tool_history,
    make_qa_tools,
)
from yaw.qa import ask_question as run_qa
from yaw.retrieval import (
    build_recall_payload,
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
)

_CID_IN_PROMPT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def _assert_search_and_grep_contracts(
    search_passages: Any,
    lexical_grep: Any,
    embed_calls: list[list[str]],
) -> int:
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
    cids = _CID_IN_PROMPT_RE.findall(grep_long)
    assert len(cids) >= 1
    return int(cids[0])


def _assert_expand_and_read_contracts(
    expand_neighbors: Any,
    read_chunk: Any,
    idx: Any,
    long_cid: int,
) -> None:
    bridge_di = idx.distinct_paths.index("bridge.md")
    bridge_cids = [int(idx.chunk_ids[i]) for i in np.flatnonzero(idx.path_idx == bridge_di)]
    assert len(bridge_cids) >= 2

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


def test_qa_tools_validation_and_search_grep_expand_read_contracts(qa_readonly_cfg: YawConfig) -> None:
    embed_calls: list[list[str]] = []

    def tracked_embed(texts: list[str]) -> Any:
        embed_calls.append(list(texts))
        return topic_embed(texts, dim=64)

    async def _run_main() -> None:
        async with _open_qa_runtime(qa_readonly_cfg, embed_fn=tracked_embed, lm=None) as rt:
            idx = get_retrieval_index(rt)
            assert idx.size >= 10
            search_passages, lexical_grep, expand_neighbors, read_chunk = (
                t.func for t in make_qa_tools(rt, allow_scout=False)
            )
            long_cid = await asyncio.to_thread(
                _assert_search_and_grep_contracts, search_passages, lexical_grep, embed_calls
            )
            await asyncio.to_thread(_assert_expand_and_read_contracts, expand_neighbors, read_chunk, idx, long_cid)
            expected_payload = await arecall_payload(rt, "orbital booster", top_k=2, allow_scout=False)
            assert (await asyncio.to_thread(search_passages, "orbital booster", top_k=2)) == format_recall_text(
                expected_payload
            )

    asyncio.run(_run_main())


def test_qa_tools_solo_chunk_expand_returns_no_matches(tmp_path: Path) -> None:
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


def test_qa_tools_honor_top_k_up_to_max_recall_cap(tmp_path: Path) -> None:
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


class _CapturePred(BaseCallback):
    def __init__(self, captured: list[dspy.Prediction]) -> None:
        self._captured = captured

    @override
    def on_module_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None) -> None:
        _ = (call_id, exception)
        if isinstance(outputs, dspy.Prediction) and hasattr(outputs, "answer") and hasattr(outputs, "history"):
            self._captured.append(outputs)


def _make_multihop_responder(observed_cids: list[int]) -> Any:
    def _responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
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

    return _responder


def test_ask_question_multihop_submit_and_zero_db_writes(qa_readonly_cfg: YawConfig) -> None:
    assert qa_readonly_cfg.db_path is not None
    observed_cids: list[int] = []
    captured_preds: list[dspy.Prediction] = []
    with _wire_qa_server(_make_multihop_responder(observed_cids)) as (lm, state):

        async def _run() -> QAResult:
            async with _open_qa_runtime(qa_readonly_cfg, lm=lm) as rt:
                assert qa_readonly_cfg.db_path is not None
                with contextlib.closing(open_readonly_db(qa_readonly_cfg.db_path)) as ro_conn:
                    ver_before = ro_conn.execute("PRAGMA data_version").fetchone()[0]
                with dspy.context(callbacks=[_CapturePred(captured_preds)]):
                    res = await aask_runtime(rt, "What unusual instrument did the Apollo 11 commander play?")
                with contextlib.closing(open_readonly_db(qa_readonly_cfg.db_path)) as ro_conn:
                    ver_after = ro_conn.execute("PRAGMA data_version").fetchone()[0]
                assert ver_before == ver_after
                return res

        res = asyncio.run(_run())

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


def _build_slip_observation(cfg: Any, idx: Any, corpus_root: Path) -> tuple[str, Any, Any, set[int], list[int]]:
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
        int(m) for pair in re.findall(r'(?:links:|,)\s*(\d+)(?:->|~pmi\("[^"]*"\)~)(\d+)', slip_obs) for m in pair
    ]
    bare_only = [cid for cid in (*next_cids, *link_cids) if cid not in seen_headers]
    assert bare_only, f"Expected bare ID in next/links outside headers: {slip_obs}"
    return slip_obs, slip_res, slip_passages, seen_headers, bare_only


def test_qa_certainty_next_links_bare_ids_rejected(qa_readonly_cfg: YawConfig) -> None:
    assert qa_readonly_cfg.corpus_root is not None
    corpus_root = qa_readonly_cfg.corpus_root

    async def _run() -> None:
        async with _open_qa_runtime(qa_readonly_cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            slip_obs, slip_res, slip_passages, seen_headers, bare_only = _build_slip_observation(
                qa_readonly_cfg, idx, corpus_root
            )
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

            with _wire_qa_server(bare_id_responder) as (lm_bare, _):
                with pytest.raises(YawRuntimeError) as exc_bare:
                    await asyncio.to_thread(
                        _ask_sync,
                        slip_agent,
                        "Which backup valve spec?",
                        rt=rt,
                        lm=lm_bare,
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_bare.value.code == "MODEL_ERROR"

    asyncio.run(_run())


def test_qa_search_passages_marks_stale_on_disk_and_consistency_error(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "u4_stale")
    assert cfg.corpus_root is not None
    _populate_qa_corpus(cfg.corpus_root)
    corpus_root = cfg.corpus_root

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            agent = build_qa_agent(make_qa_tools(rt, allow_scout=False), max_iters=2)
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

            with _wire_qa_server(stale_search_responder) as (lm_stale, _):
                with pytest.raises(YawRuntimeError) as exc_stale:
                    await asyncio.to_thread(
                        _ask_sync,
                        agent,
                        "Who commanded Apollo 11?",
                        rt=rt,
                        lm=lm_stale,
                        lm_sem=threading.Semaphore(1),
                    )
                assert exc_stale.value.code == "CONSISTENCY_ERROR"
            assert stale_obs
            assert re.search(
                rf"\[chunk_id={alpha_cid}\] \([^)]+\) score=[^:\n]+:\n\[STALE ON DISK\] alpha\.md", stale_obs[0]
            )

    asyncio.run(_run())


def test_collect_tool_history_and_concurrent_qa_isolation(qa_readonly_cfg: YawConfig) -> None:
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

    with _wire_qa_server(responder) as (lm, _):

        async def _run_concurrent() -> list[QAResult]:
            async with _open_qa_runtime(qa_readonly_cfg, lm=lm) as rt:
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


def test_read_chunk_tool_bounds_giant_passage_while_aread_chunk_payload_stays_uncropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.runtime.tools as rt_tools
    from yaw.runtime import aread_chunk_payload

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    lines = [f"TelemetryLine{i:03d} nominal payload data." for i in range(1, 25)]
    (corpus_dir / "long.md").write_text("# Long Chunk\n" + "\n".join(lines) + "\n", encoding="utf-8")
    cfg = _make_cfg(tmp_path, corpus_root=corpus_dir, chunk_size=1200, chunk_overlap=0)

    async def _run() -> None:
        async with _open_qa_runtime(cfg, lm=None) as rt:
            idx = get_retrieval_index(rt)
            long_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "long.md")

            uncropped = await aread_chunk_payload(rt, long_cid)
            uncropped_text = str(uncropped["results"][0]["text"])
            assert len(uncropped_text) > 700
            assert "[... lines " not in uncropped_text and "[... AST section cropped ...]" not in uncropped_text

            cropped = await aread_chunk_payload(rt, long_cid, max_chars=250)
            cropped_text = str(cropped["results"][0]["text"])
            assert "[... lines " in cropped_text and len(cropped_text) <= 250

            with pytest.raises(YawRuntimeError) as exc_bad_mc:
                await aread_chunk_payload(rt, long_cid, max_chars=-1)
            assert exc_bad_mc.value.code == "INVALID_INPUT"

            seen_max_chars: list[int | None] = []
            orig_read_sync = rt_tools.read_chunk_sync

            def _spy_read_sync(
                rt_arg: YawRuntime,
                chunk_id: int,
                *,
                max_chars: int | None = None,
                _admitted: bool = False,
                allow_harvest: bool = True,
                session_key: str = "default",
            ) -> Any:
                seen_max_chars.append(max_chars)
                return orig_read_sync(
                    rt_arg,
                    chunk_id,
                    max_chars=max_chars,
                    _admitted=_admitted,
                    allow_harvest=allow_harvest,
                    session_key=session_key,
                )

            monkeypatch.setattr(rt_tools, "read_chunk_sync", _spy_read_sync)

            _, _, _, read_default = (t.func for t in make_qa_tools(rt, allow_scout=False))
            out_default = await asyncio.to_thread(read_default, long_cid)
            assert "TelemetryLine001" in out_default and "TelemetryLine024" in out_default

            _, _, _, read_large_budget = (t.func for t in make_qa_tools(rt, allow_scout=False, max_chars=3000))
            await asyncio.to_thread(read_large_budget, long_cid)
            assert seen_max_chars == [max(max(cfg.chunk_size * 2, 2000) * 4, 8000), 12000]

    asyncio.run(_run())


def test_qa_surfaces_pursuit_saturation_telemetry_and_prompt_hints(qa_readonly_cfg: YawConfig) -> None:
    sig_doc = str(QASignature.__doc__ or "")
    assert "alpha_rem_sq" in sig_doc and "lex_cov_frac" in sig_doc and "saturation" in sig_doc.lower()

    observed_certainty_lines: list[str] = []

    def responder(turn_idx: int, body: dict[str, Any]) -> tuple[int, str]:
        msgs = body.get("messages", [])
        if turn_idx == 0:
            return 200, _xml_tool_reply(
                "Found query", [{"name": "search_passages", "args": {"query": "Apollo 11 commander", "top_k": 3}}]
            )
        tool_obs = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "tool")
        observed_certainty_lines.extend(line.strip() for line in tool_obs.splitlines() if "certainty:" in line)
        m = re.search(r"\[chunk_id=(\d+)\]", tool_obs)
        cid = int(m.group(1)) if m else 1
        return 200, _xml_tool_reply(
            "Certainty telemetry observed", [{"name": "submit", "args": {"answer": f"Neil Armstrong [chunk_id={cid}]"}}]
        )

    with _wire_qa_server(responder) as (lm, _):
        lm_sem = threading.Semaphore(1)

        async def _check() -> QAResult:
            async with _open_qa_runtime(qa_readonly_cfg, lm=lm) as rt:
                tools = make_qa_tools(rt, allow_scout=False)
                search_tool = next(t for t in tools if t.name == "search_passages")
                search_desc = str(search_tool.desc or "")
                assert "alpha_rem_sq" in search_desc and "lex_cov_frac" in search_desc
                agent = build_qa_agent(tools, max_iters=4)
                return await asyncio.to_thread(
                    lambda: _ask_sync(agent, "Who commanded Apollo 11?", rt=rt, lm=lm, lm_sem=lm_sem)
                )

        res = asyncio.run(_check())
    assert "Armstrong" in res.answer and len(res.citations) == 1
    assert observed_certainty_lines
    assert any("alpha_rem_sq=" in line and "lex_cov_frac=" in line for line in observed_certainty_lines)
