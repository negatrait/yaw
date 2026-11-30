"""Thin L4 DSPy ReAct question answering delegating all corpus/wiki retrieval through L3 YawRuntime."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yret
import yaw.runtime as yrt
import yaw.wiki as yw

from .core import (
    QAResult,
    YawRuntimeError,
    extract_inline_chunk_ids,
    is_strict_int,
    require_path,
    strip_inline_citations,
)

if TYPE_CHECKING:
    import dspy

    from .retrieval import RetrievalIndex
    from .runtime import YawRuntime

PASSAGE_HEAD_RE = re.compile(r"^\[chunk_id=(\d+)\]\s+\([^)\n]+\)\s+score=([-+]?\d+(?:\.\d+)?):$", re.MULTILINE)


ABSTAIN_REPLY = "Insufficient references in corpus"


def __getattr__(name: str) -> Any:
    if name != "QASignature":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import dspy

    class QASignature(dspy.Signature):
        """Answer strictly from retrieved passages: minimal canonical span (yes/no, bare entity/date/number,
        no prose) with inline [chunk_id=<int>] from hydrated passage headers (call read_chunk/expand_neighbors
        before citing next:/links: IDs), or 'Insufficient references in corpus'."""

        question: str = dspy.InputField(desc="Question to answer strictly from the indexed corpus.")
        answer: str = dspy.OutputField(desc="Minimal bare answer span with [chunk_id=<int>] (no prose), or refusal.")

    globals()["QASignature"] = QASignature
    return QASignature


def _field(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def make_qa_tools(
    rt: YawRuntime,
    *,
    allow_scout: bool = True,
    max_chars: int | None = None,
    include_title: bool = False,
    _admitted: bool = False,
) -> list[dspy.Tool]:
    """Build closure-bound DSPy tools wrapping `YawRuntime.make_runtime_tools`."""
    import dspy

    fns = yrt.make_runtime_tools(
        rt, allow_scout=allow_scout, max_chars=max_chars, include_title=include_title, _admitted=_admitted
    )
    return [dspy.Tool(fn, arg_desc=desc) for fn, desc in zip(fns, yrt.RUNTIME_TOOL_ARG_DESCS, strict=True)]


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
            val = _field(res, "value")
            if name == "submit" or _field(res, "is_error") or not isinstance(val, str):
                continue
            yield val


def collect_tool_history(pred: Any) -> tuple[list[str], int, dict[int, tuple[float, int]]]:
    """Extract tool observations, non-submit call count, and seen chunk scores from `pred.history`."""
    history_msgs = _field(_field(pred, "history"), "messages") or ()
    obs_blocks = list(iter_tool_observations(history_msgs))
    tool_calls = 0
    for msg in history_msgs:
        if (tc := _field(msg, "tool_calls")) is not None:
            for call in _field(tc, "tool_calls") or ():
                if (name := _field(call, "name", "")) and name != "submit":
                    tool_calls += 1
    seen: dict[int, tuple[float, int]] = {}
    for value in obs_blocks:
        matches = list(PASSAGE_HEAD_RE.finditer(value))
        for idx, m in enumerate(matches):
            cid, score = int(m.group(1)), float(m.group(2))
            cids = [cid]
            if " (wiki:" in m.group(0):
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(value)
                body = value[m.end() : end].split("\nnext:", 1)[0].split("\nlinks:", 1)[0].split("\nscout:", 1)[0]
                if not body.lstrip().startswith("[STALE ON DISK]"):
                    cids.extend(extract_inline_chunk_ids(body))
            for item_cid in cids:
                prev = seen.get(item_cid, (score, len(seen)))
                seen[item_cid] = (max(score, prev[0]), prev[1])
    return obs_blocks, tool_calls, seen


def build_qa_agent(
    tools: Sequence[dspy.Tool | Callable[..., Any]], *, max_iters: int = 6, artifact_path: Path | None = None
) -> dspy.ReAct:
    """Construct bare `dspy.ReAct(QASignature)` with optional validated artifact and `tool_choice='required'`."""
    import dspy

    if not is_strict_int(max_iters, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_iters must be >= 1.")
    qa_sig = globals().get("QASignature") or __getattr__("QASignature")
    agent = dspy.ReAct(qa_sig, tools=list(tools), max_iters=max_iters)
    yw.load_validated_dspy_artifact(
        agent,
        artifact_path,
        label="compiled QA program",
        schema_ok=lambda p: "react" in p and "generate_action" not in p,
        schema_error=(
            f"Compiled QA program at {artifact_path} has incompatible predictor schema "
            "(expected 'react' without 'generate_action')."
        ),
    )
    agent.react.update_config(tool_choice="required")
    return agent


def ask_question(
    question: str,
    *,
    rt: YawRuntime,
    agent: dspy.Module,
    max_citations: int = 5,
    index_snapshot: RetrievalIndex | None = None,
) -> QAResult:
    """Execute one ReAct QA episode over live `YawRuntime` (or `index_snapshot`) and disk-verify citations."""
    from dspy.utils.exceptions import AdapterParseError, ContextWindowExceededError

    if not isinstance(question, str) or not question.strip():
        raise YawRuntimeError("INVALID_INPUT", "question must be a non-empty string.")
    q = question.strip()
    if not is_strict_int(max_citations, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_citations must be >= 1.")
    initial_index = index_snapshot if index_snapshot is not None else yrt.get_retrieval_index(rt)
    if initial_index.size == 0:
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
    raw_ans = _field(pred, "answer")
    if not isinstance(raw_ans, str) or not raw_ans.strip():
        raise YawRuntimeError("MODEL_ERROR", "QA agent produced an empty answer.")
    answer = raw_ans.strip()

    history_msgs = _field(_field(pred, "history"), "messages") or ()
    _, _, seen_scores = collect_tool_history(pred)
    index = index_snapshot if index_snapshot is not None else yrt.get_retrieval_index(rt)
    inline_ids = extract_inline_chunk_ids(answer)
    for cid in inline_ids:
        if cid not in seen_scores or index.pos_of(cid) is None:
            raise YawRuntimeError("MODEL_ERROR", f"Answer cites ungrounded chunk_id={cid}.")
    abstained = strip_inline_citations(answer).rstrip(" .!").casefold().startswith(ABSTAIN_REPLY.casefold())
    if abstained:
        answer = ABSTAIN_REPLY
        chosen_ids: list[int] = []
    elif inline_ids:
        chosen_ids = inline_ids[:max_citations]
    else:
        ranked_cids = sorted(seen_scores.items(), key=lambda x: (-x[1][0], x[1][1]))
        chosen_ids = [cid for cid, _ in ranked_cids if index.pos_of(cid) is not None][:max_citations]
    citations = ()
    if chosen_ids:
        db_path = require_path(rt.config.db_path, "db_path")
        corpus_root = require_path(rt.config.corpus_root, "corpus_root")
        wiki_root = Path(rt.config.wiki_root).resolve() if rt.config.wiki_root is not None else None
        raw_root = yrt.resolve_raw_root(rt.config)
        raw_citations = yret.hydrate_chunk_ids(
            index,
            [(cid, seen_scores[cid][0]) for cid in chosen_ids],
            corpus_root,
            conn=yrt.get_ro_conn(rt, db_path),
            strict=True,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
        citations = yw.verify_wiki_passages_freshness(raw_citations, corpus_root, wiki_root, raw_root=raw_root)
        for hp in citations:
            if hp.stale_on_disk:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR",
                    f"Cited wiki passage chunk_id={hp.pointer.chunk_id} failed disk provenance verification.",
                )

    return QAResult(
        question=q,
        answer=answer,
        citations=tuple([hp.pointer.span_label for hp in citations]),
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
    import dspy

    if not isinstance(question, str) or not question.strip():
        raise YawRuntimeError("INVALID_INPUT", "question must be a non-empty string.")
    q = question.strip()
    async with yrt.admit_qa_run(rt):
        if yrt.get_retrieval_index(rt).size == 0:
            raise YawRuntimeError("EMPTY_INDEX", "Cannot answer question on an empty corpus index.")
        resolved_artifact = artifact_path if artifact_path is not None else yrt.resolve_program_path(rt.config)
        tools = make_qa_tools(rt, allow_scout=allow_scout, _admitted=True)
        agent = build_qa_agent(tools, max_iters=rt.config.react_max_iters, artifact_path=resolved_artifact)

        def _run_sync() -> QAResult:
            with dspy.context(lm=rt.lm):
                return ask_question(q, rt=rt, agent=agent)

        return await asyncio.to_thread(_run_sync)
