"""End-to-end 4-stage GEPA optimization, Gold Digger lifting, and reflection model routing tests."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.optimize.optimize_helpers import make_sample_bundle, wire_opt_server
from tests.wire_replay import tool_reply, topic_embed
from yaw.core import YawConfig
from yaw.datasets import DatasetBundle
from yaw.optimize import optimize_dspy
from yaw.qa import ABSTAIN_REPLY, build_qa_agent
from yaw.wiki import build_scout_predictor, create_lm, lint_wiki

_G3_TOPICS = (
    ("uneven", "static"),
    ("prompt", "requests"),
    ("lengths",),
    ("q0",),
    ("q1",),
    ("q2",),
    ("extra0",),
    ("extra1",),
    ("alpha",),
    ("beta",),
    ("gamma",),
    ("delta",),
    ("epsilon",),
    ("zeta",),
    ("eta",),
    ("theta",),
    ("iota",),
    ("kappa",),
    ("lambda",),
    ("mineral",),
    ("survey",),
    ("continuous", "batching", "iteration", "scheduling"),
    ("paged", "attention", "fragmentation"),
)


def _g3_turn_slice(msgs: Sequence[Mapping[str, Any]]) -> tuple[str, str, bool]:
    cur_start = max(
        (
            i
            for i, m in enumerate(msgs)
            if m.get("role") == "user"
            and any(k in str(m.get("content", "")) for k in ("[[ ## query ## ]]", "[[ ## question ## ]]"))
        ),
        default=0,
    )
    cur_msgs = msgs[cur_start:]
    cur_user = str(msgs[cur_start].get("content", "")) if cur_msgs else ""
    cur_blob = json.dumps(cur_msgs)
    return cur_user, cur_blob, any(m.get("role") == "tool" for m in cur_msgs)


def _g3_scout_reply(
    payload: dict[str, Any], tool_names: set[str], cur_user: str, cur_blob: str, has_tool_obs: bool
) -> tuple[int, dict[str, Any] | str]:
    cids = [int(c) for c in re.findall(r"\[chunk_id=(\d+)\]", cur_user + cur_blob)]
    if "Mars launch frequency" in cur_user:
        card = {
            "slug": "mars-abstain",
            "pref_label": "Mars Launch",
            "alt_labels": "none",
            "related_titles": "none",
            "kind": "concept",
            "body": "ABSTAIN",
        }
    elif tool_names and not has_tool_obs:
        return 200, tool_reply(
            "Dig gold chunk via lexical_grep", [{"name": "lexical_grep", "args": {"query": "extra0", "top_k": 2}}]
        )
    else:
        cb_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*cb\.md:", cur_blob)
        cid = int(cb_match.group(1)) if cb_match else (cids[-1] if cids else 1)
        card = {
            "slug": "continuous-batching-uneven-prompts",
            "pref_label": "Continuous Batching for Uneven Prompt Lengths",
            "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduling",
            "related_titles": "Continuous Batching",
            "kind": "concept",
            "body": f"Continuous batching handles uneven prompt lengths via iteration scheduling [chunk_id={cid}].",
        }
    if tool_names:
        return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
    if "response_format" in payload:
        return 200, json.dumps(card)
    return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])


def _g3_qa_reply(cur_user: str, cur_blob: str, has_tool_obs: bool) -> tuple[int, dict[str, Any]]:
    if not has_tool_obs:
        q = "Paged attention" if "fragmentation" in cur_user else "Continuous Batching"
        return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": q, "top_k": 5}}])
    cids = re.findall(r"\[chunk_id=(\d+)\]", cur_blob)
    cite = f" [chunk_id={cids[0]}]" if cids else ""
    if "Mars launch frequency" in cur_user:
        ans = ABSTAIN_REPLY
    elif "fragmentation" in cur_user:
        ans = f"Paged attention{cite}"
    else:
        ans = f"Iteration-level scheduling{cite}"
    return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": ans}}])


def _g3_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
    msgs = payload.get("messages", [])
    tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
    cur_user, cur_blob, has_tool_obs = _g3_turn_slice(msgs)
    if not tool_names and "examples_with_feedback" in cur_blob:
        return 200, json.dumps({"new_instruction": "Ground citations strictly with [chunk_id]."})
    if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
        return _g3_scout_reply(payload, tool_names, cur_user, cur_blob, has_tool_obs)
    return _g3_qa_reply(cur_user, cur_blob, has_tool_obs)


def _g3_embed(texts: list[str]) -> NDArray[np.float32]:
    return topic_embed(texts, dim=64, topics=_G3_TOPICS, weight=1.0, noise_scale=0.0005)


def test_optimize_dspy_4_stage_end_to_end_pass2_lift_and_artifact_reload(
    tmp_path: Path, g3_bundle: DatasetBundle
) -> None:
    with wire_opt_server(_g3_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(g3_bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=True,
            stage="all",
            embed_fn=_g3_embed,
            student_lm=create_lm(cfg, temperature=1.0),
        )

        assert audit["stage"] == "all"
        assert audit["scout_train_size"] >= 1
        assert audit["scout_program_path"] is not None
        assert audit["program_path"] is not None
        assert audit["trainset_pass1_r5"] is not None
        assert audit["trainset_pass2_r5"] is not None
        assert audit["trainset_pass2_r5"] > audit["trainset_pass1_r5"]

        scout_path = Path(audit["scout_program_path"])
        qa_path = Path(audit["program_path"])
        wiki_dir = Path(audit["wiki_root"])
        assert scout_path.is_file()
        assert qa_path.is_file()
        assert wiki_dir.is_dir() and any(wiki_dir.glob("*.md"))

        reloaded_scout = build_scout_predictor(artifact_path=scout_path)
        reloaded_qa = build_qa_agent([], max_iters=3, artifact_path=qa_path)
        assert reloaded_scout.get_lm() is None
        assert reloaded_qa.get_lm() is None

        lint_report = lint_wiki(
            replace_cfg := YawConfig(workspace_root=ws, corpus_root=g3_bundle.documents_root, wiki_root=wiki_dir)
        )
        assert replace_cfg.wiki_root == wiki_dir
        assert lint_report.ok


def test_optimize_dspy_staged_scout_then_qa_preserves_scout_artifact(tmp_path: Path, g3_bundle: DatasetBundle) -> None:
    with wire_opt_server(_g3_responder) as (base_url, _):
        ws_staged = tmp_path / "ws_staged"
        ws_staged.mkdir()
        cfg_staged = YawConfig(
            workspace_root=ws_staged,
            base_url=base_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        scout_only = optimize_dspy(
            cfg_staged,
            datasets=str(g3_bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_g3_embed,
            student_lm=create_lm(cfg_staged, temperature=1.0),
        )
        assert scout_only["stage"] == "scout"
        assert scout_only["program_path"] is None
        assert scout_only["scout_program_path"] is not None
        assert Path(scout_only["scout_program_path"]).is_file()

        qa_only = optimize_dspy(
            cfg_staged,
            datasets=str(g3_bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=False,
            stage="qa",
            embed_fn=_g3_embed,
            student_lm=create_lm(cfg_staged, temperature=1.0),
        )
        assert qa_only["stage"] == "qa"
        assert qa_only["program_path"] is not None
        assert Path(qa_only["program_path"]).is_file()
        assert Path(qa_only["scout_program_path"]).is_file()


def test_react_gold_digger_scout_gepa_and_pass2_recall_lift(tmp_path: Path) -> None:
    """Scout Gold Digger lifts Pass-1 r5==0.0 via FTS5 lexical_grep + graph diffusion on a real corpus."""
    corpus = [
        {
            "idx": "slot_engine",
            "title": "Slot Engine",
            "text": "Iteration-level scheduler zqzqslotengine packs variable sequences.",
        },
        *[
            {
                "idx": f"pad_{i}",
                "title": f"Static Padding {i}",
                "text": (
                    f"Static buffer {tag} allocation; see zqzqslotengine notes."
                    if i == 0
                    else f"Static buffer {tag} fixed slot padding {i}."
                ),
            }
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "zeta"))
        ],
        *[
            {"idx": f"misc_{i}", "title": f"Archive {i}", "text": f"Unrelated archive note {tag}."}
            for i, tag in enumerate(("eta", "theta"))
        ],
    ]
    questions = [
        {
            "question": "uneven prompt lengths q0 q1 q2",
            "answer": "Iteration-level scheduler",
            "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
        },
        {
            "question": "uneven prompt lengths q0 q1 q2 followup",
            "answer": "Iteration-level scheduler",
            "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
        },
    ]
    bundle = make_sample_bundle(tmp_path, "sample", corpus, questions)

    topics = (
        ("uneven", "static"),
        ("prompt", "buffer"),
        ("lengths", "fixed"),
        ("q0",),
        ("q1",),
        ("q2",),
        ("alpha",),
        ("beta",),
        ("gamma",),
        ("delta",),
        ("epsilon",),
        ("zeta",),
        ("eta",),
        ("theta",),
        ("iteration", "scheduler", "variable", "sequences", "slot", "engine"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=1.0, noise_scale=0.0005)

    scout_dug_tools: list[str] = []
    tool_lock = threading.Lock()

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        blob = json.dumps(msgs)
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not tool_names and "examples_with_feedback" in blob:
            return 200, json.dumps({"new_instruction": "Dig zqzqslotengine via lexical_grep."})
        if "pref_label" in json.dumps(payload.get("tools", [])):
            if not has_tool_obs:
                with tool_lock:
                    scout_dug_tools.append("lexical_grep")
                return 200, tool_reply(
                    "Dig slot engine gold chunk",
                    [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}],
                )
            slot_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*slot_engine\.md:", blob)
            cid = int(slot_match.group(1)) if slot_match else 999999
            return 200, tool_reply(
                "Submit Gold Digger SKOS card",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "uneven-prompts-slot-engine",
                            "pref_label": "Slot Engine for Uneven Prompt Lengths",
                            "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduler, variable sequences",
                            "related_titles": "Slot Engine",
                            "kind": "concept",
                            "body": f"Uneven prompt lengths route to the slot engine scheduler [chunk_id={cid}].",
                        },
                    }
                ],
            )
        if not has_tool_obs:
            return 200, tool_reply(
                "Search", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Iteration-level scheduler{cite}"}}])

    with wire_opt_server(_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="all",
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
            reflection_lm=create_lm(cfg, temperature=1.0),
        )

    assert "lexical_grep" in scout_dug_tools
    assert audit["trainset_pass1_r5"] == pytest.approx(0.0)
    assert audit["trainset_pass2_r5"] is not None and audit["trainset_pass2_r5"] > 0.0
    scout_prog_path = Path(audit["scout_program_path"])
    assert scout_prog_path.is_file()
    scout_prog = json.loads(scout_prog_path.read_text(encoding="utf-8"))
    assert isinstance(scout_prog.get("react"), dict) and "generate_action" not in scout_prog


def _build_reflection_callbacks() -> tuple[Any, Any, Any, dict[str, list[str]]]:
    topics = (
        ("uneven", "static"),
        ("prompt", "buffer"),
        ("lengths", "fixed"),
        ("q0",),
        ("q1",),
        ("q2",),
        ("alpha",),
        ("beta",),
        ("gamma",),
        ("delta",),
        ("epsilon",),
        ("zeta",),
        ("iteration", "scheduler", "variable", "sequences", "slot", "engine"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=1.0, noise_scale=0.0005)

    captured: dict[str, list[str]] = {
        "student_models": [],
        "student_turn_budgets": [],
        "reflection_models": [],
        "reflection_prompts": [],
    }
    lock = threading.Lock()

    def _student_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        cur_start = max(
            (
                i
                for i, m in enumerate(msgs)
                if m.get("role") == "user"
                and any(k in str(m.get("content", "")) for k in ("[[ ## query ## ]]", "[[ ## question ## ]]"))
            ),
            default=0,
        )
        cur_msgs = msgs[cur_start:]
        cur_user = str(msgs[cur_start].get("content", "")) if cur_msgs else ""
        cur_blob = json.dumps(cur_msgs)
        with lock:
            captured["student_models"].append(str(payload.get("model", "")))
            if m_tb := re.search(r"Turn \d+ of \d+", cur_blob):
                captured["student_turn_budgets"].append(m_tb.group(0))
        has_tool_obs = any(m.get("role") == "tool" for m in cur_msgs)
        if "pref_label" in json.dumps(payload.get("tools", [])):
            if "Mars launch frequency" in cur_user:
                return 200, tool_reply(
                    "Abstain",
                    [
                        {
                            "name": "submit",
                            "args": {
                                "slug": "mars-abstain",
                                "pref_label": "Mars",
                                "alt_labels": "none",
                                "related_titles": "none",
                                "kind": "concept",
                                "body": "ABSTAIN",
                            },
                        }
                    ],
                )
            if not has_tool_obs:
                return 200, tool_reply(
                    "Dig gold chunk", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
                )
            slot_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*slot_engine\.md:", cur_blob)
            cid = int(slot_match.group(1)) if slot_match else 1
            return 200, tool_reply(
                "Submit bridge",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "uneven-prompts-slot-engine",
                            "pref_label": "Slot Engine for Uneven Prompt Lengths",
                            "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduler",
                            "related_titles": "Slot Engine",
                            "kind": "concept",
                            "body": f"Uneven prompt lengths route to the slot engine scheduler [chunk_id={cid}].",
                        },
                    }
                ],
            )
        if not has_tool_obs:
            return 200, tool_reply(
                "Search", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", cur_blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Iteration-level scheduler{cite}"}}])

    def _reflection_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, str]:
        msgs = payload.get("messages", [])
        with lock:
            captured["reflection_models"].append(str(payload.get("model", "")))
            captured["reflection_prompts"].append(json.dumps(msgs))
        return 200, json.dumps({"new_instruction": "Dig missed hops and bridge with SKOS."})

    return _embed, _student_responder, _reflection_responder, captured


def test_decoupled_reflection_lm_routes_frontier_model_and_bootstraps_demos(
    tmp_path: Path, reflection_bundle: DatasetBundle
) -> None:
    """Gate 2: decoupled reflection_model/reflection_base_url, max_iters 8..12, no brevity bias, and demos."""
    _embed, _student_responder, _reflection_responder, captured = _build_reflection_callbacks()
    with (
        wire_opt_server(_student_responder) as (stu_url, _),
        wire_opt_server(_reflection_responder) as (ref_url, _),
    ):
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=stu_url,
            qa_model="student-slm-4b",
            reflection_model="frontier-reflector",
            reflection_base_url=ref_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(reflection_bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
        )

    assert captured["student_models"] and all(m == "student-slm-4b" for m in captured["student_models"])
    assert captured["reflection_models"] and all(m == "frontier-reflector" for m in captured["reflection_models"])
    assert captured["student_turn_budgets"]
    budget_max = max(int(tb.split(" of ")[1]) for tb in captured["student_turn_budgets"])
    assert 8 <= budget_max <= 12
    assert captured["reflection_prompts"] and all("be concise" not in p.lower() for p in captured["reflection_prompts"])
    scout_payload = json.loads(Path(audit["scout_program_path"]).read_text(encoding="utf-8"))
    assert len(scout_payload["react"]["demos"]) >= 1


def test_empty_reflection_model_falls_back_to_student_qa_model(
    tmp_path: Path, reflection_bundle: DatasetBundle
) -> None:
    _embed, _student_responder, _reflection_responder, _ = _build_reflection_callbacks()
    with wire_opt_server(
        lambda t, p: (
            _reflection_responder(t, p)
            if not p.get("tools") and "examples_with_feedback" in json.dumps(p.get("messages", []))
            else _student_responder(t, p)
        )
    ) as (fb_url, st_fb):
        ws_fb = tmp_path / "ws_fb"
        ws_fb.mkdir()
        cfg_fb = YawConfig(
            workspace_root=ws_fb,
            base_url=fb_url,
            qa_model="shared-slm",
            reflection_model="",
            reflection_base_url="",
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        optimize_dspy(
            cfg_fb,
            datasets=str(reflection_bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
        )
    assert st_fb["chat_requests"]
    assert all(req["model"] == "shared-slm" for req in st_fb["chat_requests"])
