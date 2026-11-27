"""Thin L4 DSPy ReAct question answering delegating all corpus/wiki retrieval through L3 YawRuntime."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import dspy
from dspy.utils.exceptions import AdapterParseError, ContextWindowExceededError

from .core import (
    QAResult,
    YawRuntimeError,
    extract_inline_chunk_ids,
    is_strict_int,
    require_path,
)
from .retrieval import (
    RetrievalIndex,
    format_recall_text,
    hydrate_chunk_ids,
)
from .runtime import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    admit_qa_run,
    aexpand_neighbors_payload,
    alexical_grep_payload,
    aread_chunk_payload,
    arecall_payload,
    call_on_loop,
    get_retrieval_index,
    resolve_program_path,
)
from .wiki import verify_wiki_passages_freshness

_MAX_TOP_K = MAX_RECALL_TOP_K
PASSAGE_HEAD_RE = re.compile(r"^\[chunk_id=(\d+)\]\s+\([^)\n]+\)\s+score=([-+]?\d+(?:\.\d+)?):$", re.MULTILINE)
_QUERY_DESC = {"query": "Non-empty search query.", "top_k": f"Max passages to return (1..{_MAX_TOP_K})."}
_CHUNK_DESC = "Chunk ID from a prior [chunk_id=<int>] header."


ABSTAIN_REPLY = "Insufficient references in corpus"


class QASignature(dspy.Signature):
    """Verify multi-hop facts via tools and answer with ONLY the minimal canonical answer span grounded in retrieved
    passages plus inline [chunk_id=<int>] citations — 'yes'/'no' for polar questions, bare entity/title/date/number/
    single primary term without qualifiers, lists, or explanatory sentences — or 'Insufficient references in corpus'."""

    question: str = dspy.InputField(desc="Question to answer strictly from the indexed corpus.")
    answer: str = dspy.OutputField(desc="Minimal bare answer span with [chunk_id=<int>] (no prose), or refusal.")


def _field(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _require_query(query: str) -> str:
    if not isinstance(query, str) or not (q := query.strip()):
        raise ValueError("query must be a non-empty string.")
    return q


def _require_top_k(top_k: int) -> int:
    if not is_strict_int(top_k, min_value=1, max_value=_MAX_TOP_K):
        raise ValueError(f"top_k must be an integer between 1 and {_MAX_TOP_K}.")
    return top_k


def _require_chunk_id(chunk_id: int) -> int:
    if not is_strict_int(chunk_id, min_value=1):
        raise ValueError("chunk_id must be a positive integer.")
    return chunk_id


def _invoke_rt_tool(rt: YawRuntime, coro: Coroutine[Any, Any, dict[str, Any]]) -> str:
    try:
        payload = call_on_loop(rt, coro)
    except YawRuntimeError as exc:
        if exc.code == "INVALID_INPUT":
            raise ValueError(exc.detail) from None
        raise
    return format_recall_text(payload)


def make_qa_tools(
    rt: YawRuntime,
    *,
    allow_scout: bool = True,
    _admitted: bool = False,
) -> list[dspy.Tool]:
    """Build closure-bound DSPy tools delegating all retrieval/hydration/scouting through YawRuntime."""

    def search_passages(query: str, top_k: int = 8) -> str:
        """Search corpus passages using hybrid 1-bit RaBitQ, lexical, and citation diffusion ranking."""
        q, k = _require_query(query), _require_top_k(top_k)
        return _invoke_rt_tool(rt, arecall_payload(rt, q, top_k=k, allow_scout=allow_scout, _admitted=_admitted))

    def lexical_grep(query: str, top_k: int = 10) -> str:
        """Run zero-embedder FTS5 keyword grep over indexed passages."""
        q, k = _require_query(query), _require_top_k(top_k)
        return _invoke_rt_tool(rt, alexical_grep_payload(rt, q, top_k=k, _admitted=_admitted))

    def expand_neighbors(chunk_id: int, top_k: int = 6) -> str:
        """Expand isotropic, lexical, citation-diffusion, and same-AST-island neighbor passages for chunk_id."""
        cid, k = _require_chunk_id(chunk_id), _require_top_k(top_k)
        return _invoke_rt_tool(rt, aexpand_neighbors_payload(rt, cid, top_k=k, _admitted=_admitted))

    def read_chunk(chunk_id: int) -> str:
        """Read the exact hydrated passage for a single chunk_id."""
        cid = _require_chunk_id(chunk_id)
        return _invoke_rt_tool(rt, aread_chunk_payload(rt, cid, _admitted=_admitted))

    return [
        dspy.Tool(search_passages, arg_desc=_QUERY_DESC),
        dspy.Tool(lexical_grep, arg_desc=_QUERY_DESC),
        dspy.Tool(expand_neighbors, arg_desc={"chunk_id": _CHUNK_DESC, "top_k": _QUERY_DESC["top_k"]}),
        dspy.Tool(read_chunk, arg_desc={"chunk_id": _CHUNK_DESC}),
    ]


def iter_tool_observations(history_msgs: Sequence[Any]) -> Iterator[str]:
    """Yield successful text results from live or serialized DSPy ToolCalls."""
    for msg in history_msgs:
        if (tc := _field(msg, "tool_calls")) is None:
            continue
        calls = _field(tc, "tool_calls") or ()
        tcr = _field(tc, "tool_call_results")
        results = tcr if isinstance(tcr, list | tuple) else _field(tcr, "tool_call_results")
        if not results:
            continue
        by_id = {cid: _field(c, "name", "") for c in calls if (cid := _field(c, "id")) is not None}
        for i, res in enumerate(results):
            pos_name = _field(calls[i], "name", "") if i < len(calls) else ""
            name = _field(res, "name") or by_id.get(_field(res, "tool_call_id")) or pos_name
            if name == "submit" or _field(res, "is_error") or not isinstance(val := _field(res, "value"), str):
                continue
            yield val


def _seen_chunks_from_observations(observations: Iterable[str]) -> dict[int, tuple[float, int]]:
    seen: dict[int, tuple[float, int]] = {}
    for value in observations:
        for m in PASSAGE_HEAD_RE.finditer(value):
            cid, score = int(m.group(1)), float(m.group(2))
            prev = seen.get(cid, (score, len(seen)))
            seen[cid] = (max(score, prev[0]), prev[1])
    return seen


def collect_tool_history(pred: Any) -> tuple[list[str], int, dict[int, tuple[float, int]]]:
    """Extract tool observations, non-submit call count, and seen chunk scores from `pred.history`."""
    history_msgs = _field(_field(pred, "history"), "messages") or ()
    obs_blocks = list(iter_tool_observations(history_msgs))
    tool_calls = 0
    for msg in history_msgs:
        if (tc := _field(msg, "tool_calls")) is None:
            continue
        for call in _field(tc, "tool_calls") or ():
            if (name := _field(call, "name", "")) and name != "submit":
                tool_calls += 1
    return obs_blocks, tool_calls, _seen_chunks_from_observations(obs_blocks)


def _validate_compiled_program_schema(artifact_path: Path) -> None:
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("INVALID_INPUT", f"Invalid compiled QA program JSON at {artifact_path}: {exc}") from exc
    if not isinstance(payload, dict) or "react" not in payload or "generate_action" in payload:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Compiled QA program at {artifact_path} has incompatible predictor schema "
            "(expected 'react' without 'generate_action').",
        )


def build_qa_agent(
    tools: Sequence[dspy.Tool | Callable[..., Any]], *, max_iters: int = 6, artifact_path: Path | None = None
) -> dspy.ReAct:
    """Construct bare `dspy.ReAct(QASignature)` with optional validated artifact and `tool_choice='required'`."""
    if not is_strict_int(max_iters, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_iters must be >= 1.")
    agent = dspy.ReAct(QASignature, tools=list(tools), max_iters=max_iters)
    if artifact_path is not None and artifact_path.is_file():
        _validate_compiled_program_schema(artifact_path)
        agent.load(str(artifact_path))
        agent.set_lm(None)
    agent.react.update_config(tool_choice="required")
    return agent


def _select_grounded_citations(
    answer: str, seen_scores: Mapping[int, tuple[float, int]], index: RetrievalIndex, max_citations: int
) -> list[int]:
    inline_ids = extract_inline_chunk_ids(answer)
    for cid in inline_ids:
        if cid not in seen_scores or index.pos_of(cid) is None:
            raise YawRuntimeError("MODEL_ERROR", f"Answer cites ungrounded chunk_id={cid}.")
    chosen = inline_ids or [
        cid
        for cid, _ in sorted(seen_scores.items(), key=lambda x: (-x[1][0], x[1][1]))
        if index.pos_of(cid) is not None
    ]
    return chosen[:max_citations]


def ask_question(
    question: str,
    *,
    rt: YawRuntime,
    agent: dspy.Module,
    max_citations: int = 5,
    index_snapshot: RetrievalIndex | None = None,
) -> QAResult:
    """Execute one ReAct QA episode against a pinned `RetrievalIndex` snapshot and disk-verify citations."""
    if not isinstance(question, str) or not (q := question.strip()):
        raise YawRuntimeError("INVALID_INPUT", "question must be a non-empty string.")
    if not is_strict_int(max_citations, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_citations must be >= 1.")
    index = index_snapshot if index_snapshot is not None else get_retrieval_index(rt)
    if index.size == 0:
        raise YawRuntimeError("EMPTY_INDEX", "Index contains 0 chunks.")

    try:
        pred = agent(question=q)
    except (AdapterParseError, ContextWindowExceededError, ValueError) as exc:
        raise YawRuntimeError("MODEL_ERROR", f"QA model returned an invalid tool response: {exc}") from exc
    termination_reason = getattr(pred, "termination_reason", None)
    if termination_reason is not None and termination_reason not in ("submit", "forced_submit"):
        raise YawRuntimeError(
            "MODEL_ERROR",
            f"QA agent terminated without submit (termination_reason={termination_reason!r}).",
        )
    if not isinstance(raw_ans := _field(pred, "answer"), str) or not (answer := raw_ans.strip()):
        raise YawRuntimeError("MODEL_ERROR", "QA agent produced an empty answer.")

    history_msgs = _field(_field(pred, "history"), "messages") or ()
    _, _, seen_scores = collect_tool_history(pred)
    chosen_ids = _select_grounded_citations(answer, seen_scores, index, max_citations)
    citations = ()
    if chosen_ids:
        db_path = require_path(rt.config.db_path, "db_path")
        corpus_root = require_path(rt.config.corpus_root, "corpus_root")
        wiki_root = Path(rt.config.wiki_root).resolve() if rt.config.wiki_root is not None else None
        raw_citations = hydrate_chunk_ids(
            index,
            [(cid, seen_scores[cid][0]) for cid in chosen_ids],
            corpus_root,
            conn=db_path,
            strict=True,
            wiki_root=wiki_root,
        )
        citations = verify_wiki_passages_freshness(raw_citations, corpus_root, wiki_root)
        for hp in citations:
            if hp.stale_on_disk:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR",
                    f"Cited wiki passage chunk_id={hp.pointer.chunk_id} failed disk provenance verification.",
                )

    return QAResult(
        question=q,
        answer=answer,
        citations=tuple(hp.pointer.span_label for hp in citations),
        passages=citations,
        turns=len(history_msgs),
    )


async def aask_runtime(
    rt: YawRuntime,
    question: str,
    *,
    artifact_path: Path | None = None,
    allow_scout: bool = True,
) -> QAResult:
    """Run ReAct QA over a live YawRuntime under upfront semaphore admission and task tracking."""
    if not isinstance(question, str) or not (q := question.strip()):
        raise YawRuntimeError("INVALID_INPUT", "question must be a non-empty string.")
    async with admit_qa_run(rt):
        index_snapshot = get_retrieval_index(rt)
        if index_snapshot.size == 0:
            raise YawRuntimeError("EMPTY_INDEX", "Cannot answer question on an empty corpus index.")
        resolved_artifact = artifact_path if artifact_path is not None else resolve_program_path(rt.config)
        tools = make_qa_tools(rt, allow_scout=allow_scout, _admitted=True)
        agent = build_qa_agent(tools, max_iters=rt.config.react_max_iters, artifact_path=resolved_artifact)
        active_lm = rt.lm

        def _run_sync() -> QAResult:
            with dspy.context(lm=active_lm):
                return ask_question(q, rt=rt, agent=agent, index_snapshot=index_snapshot)

        return await asyncio.to_thread(_run_sync)
