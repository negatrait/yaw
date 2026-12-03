"""Tests for optimize_dspy splitting, file locks, native GEPA proposer, and state isolation."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, cast

import dspy
import numpy as np
import pytest
from filelock import FileLock
from numpy.typing import NDArray

from tests.optimize.optimize_helpers import make_sample_bundle, wire_opt_server
from tests.wire_replay import tool_reply, topic_embed
from yaw.core import YawConfig, YawRuntimeError, require_path, resolve_coco_state_root
from yaw.datasets import (
    DEFAULT_GEPA_DATASETS,
    DatasetBundle,
    prepare_sharded_dataset_bundle,
    select_disjoint_dev_indices,
)
from yaw.optimize import optimize_dspy
from yaw.optimize.datasets import (
    build_train_val_splits as _build_train_val_splits,
)
from yaw.optimize.datasets import (
    load_slice as _load_slice,
)
from yaw.optimize.datasets import (
    resolve_dataset_refs as _resolve_dataset_refs,
)
from yaw.optimize.datasets import (
    scan_split_scout_candidates,
)
from yaw.wiki import create_lm


def test_optimizers_reject_held_out_datasets_and_bad_slice_specs(tmp_path: Path) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    with pytest.raises(YawRuntimeError, match="held-out"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=0)
    for held_ds in ("enterprise_rag_bench_bench", "enterprise_rag_bench_bench@disjoint:5:1", "nq"):
        for off in (0, 10):
            with pytest.raises(YawRuntimeError, match="held-out") as exc_held:
                optimize_dspy(cfg, datasets=held_ds, query_offset=off)
            assert exc_held.value.code == "INVALID_INPUT"
    for bad_off, bad_max in ((1, 10), (162, 1), (150, 20)):
        with pytest.raises(YawRuntimeError, match="162") as exc_erb:
            optimize_dspy(cfg, datasets="enterprise_rag_bench_dev", query_offset=bad_off, max_queries=bad_max)
        assert exc_erb.value.code == "INVALID_INPUT"
    for bad_spec in ("hotpotqa:bad:2", "hotpotqa@disjoint:0:0", "lveval@disjoint:5:1", "hotpotqa:10:0"):
        with pytest.raises(YawRuntimeError) as exc_spec:
            optimize_dspy(cfg, datasets=bad_spec)
        assert exc_spec.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="stage") as exc_stage:
        optimize_dspy(cfg, datasets="sample", stage=cast(Any, "invalid"))
    assert exc_stage.value.code == "INVALID_INPUT"
    with pytest.raises(
        YawRuntimeError, match=r"Prepared dataset bundle not found.*scripts\.download_datasets --dataset"
    ) as exc_missing:
        optimize_dspy(cfg, datasets="hotpotqa", query_offset=10)
    assert exc_missing.value.code == "INVALID_INPUT"


def test_optimize_dspy_rejects_invalid_numeric_and_wiki_root_args(tmp_path: Path) -> None:
    guard_cfg = YawConfig(workspace_root=tmp_path / "int_guard")
    for param, bad_vals in (
        ("max_queries", (0, -1, True, False)),
        ("query_offset", (-1, True, False)),
        ("threads", (0, -1, True, False)),
        ("max_metric_calls", (0, -1, True, False)),
        ("wiki_root", ("", "   ", True, 123, guard_cfg.workspace_root)),
    ):
        for bad_val in bad_vals:
            with pytest.raises(YawRuntimeError, match=param) as exc:
                cast(Any, optimize_dspy)(guard_cfg, datasets="sample", **{param: bad_val})
            assert exc.value.code == "INVALID_INPUT"
    assert not (tmp_path / "int_guard" / ".yaw").exists()
    assert not list(tmp_path.rglob("*.db"))


def test_gepa_rejects_competing_writer(tmp_path):
    cfg = YawConfig(workspace_root=tmp_path)
    lock_path = cfg.for_optimization().lock_path
    assert lock_path is not None
    lock_path.parent.mkdir(parents=True)
    with FileLock(str(lock_path), timeout=0), pytest.raises(YawRuntimeError, match="BUSY"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=10)


def test_optimize_dspy_uses_default_gepa_proposer_and_scout_candidates_gate_on_should_queue_scout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import yaw.runtime as yrt
    import yaw.wiki as ywiki
    from tests.wire_replay import make_test_config

    seen_proposers: list[Any] = []
    orig_gepa = dspy.GEPA

    def _spy_gepa(*args: Any, **kwargs: Any) -> Any:
        seen_proposers.append(kwargs.get("instruction_proposer"))
        return orig_gepa(*args, **kwargs)

    monkeypatch.setattr(dspy, "GEPA", _spy_gepa)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        blob = json.dumps(msgs)
        if not tool_names and "examples_with_feedback" in blob:
            return 200, json.dumps({"new_instruction": "Use search_passages and cite [chunk_id=<int>]."})
        if not any(m.get("role") == "tool" for m in msgs):
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Apollo 11", "top_k": 1}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Armstrong [chunk_id={cids[0]}]"}}])

    corpus = [
        {"idx": "a", "title": "Apollo 11", "text": "Neil Armstrong commanded Apollo 11."},
        {"idx": "b", "title": "Gemini", "text": "Gemini 8 docked with Agena."},
    ]
    qa_rows = [
        {
            "question": "Who commanded Apollo 11?",
            "answer": "Armstrong",
            "gold_docs": ["Apollo 11\nNeil Armstrong commanded Apollo 11."],
        },
        {
            "question": "What docked with Agena?",
            "answer": "Gemini 8",
            "gold_docs": ["Gemini\nGemini 8 docked with Agena."],
        },
    ]
    bundle = make_sample_bundle(tmp_path / "gp", "sample", corpus, qa_rows)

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
        optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="qa",
            embed_fn=lambda ts: topic_embed(ts, dim=16, topics=(("apollo", "armstrong"), ("gemini", "agena"))),
        )
        assert seen_proposers == [None]

        # scan_split_scout_candidates uses recall_core_sync(top_k=5, include_wiki=False) & real should_queue_scout
        rt_cfg = make_test_config(tmp_path / "fb_rt", chunk_size=500, chunk_overlap=0, min_chunk_size=10)
        assert rt_cfg.corpus_root is not None
        rt_cfg.corpus_root.mkdir(parents=True)
        (rt_cfg.corpus_root / "z0.md").write_text("# Zirconium Alpha\nZirconium alpha calibration.\n", encoding="utf-8")
        (rt_cfg.corpus_root / "w0.md").write_text(
            "# Warehouse 0\nWarehouse inventory ledger zqzqfacet0.\n", encoding="utf-8"
        )
        for i in range(1, 10):
            (rt_cfg.corpus_root / f"w{i}.md").write_text(
                f"# Warehouse {i}\nWarehouse inventory ledger {i}.\n", encoding="utf-8"
            )

        async def _check_scout_gate() -> None:
            async with yrt.runtime_lifespan(
                rt_cfg,
                live=False,
                wait_for_ready=True,
                embed_fn=lambda ts: topic_embed(
                    ts,
                    dim=16,
                    topics=(("zirconium", "alpha", "calibration"), ("warehouse", "inventory", "ledger")),
                    weight=2.0,
                    noise_scale=0.001,
                ),
                enable_scout=False,
            ) as rt:
                ex_hit = dspy.Example(
                    question="Zirconium alpha",
                    gold_answers=["Zirconium alpha calibration"],
                    gold_docs=["Zirconium Alpha\nZirconium alpha calibration."],
                )
                ex_gap = dspy.Example(
                    question="Warehouse inventory",
                    gold_answers=["Warehouse inventory ledger 0"],
                    gold_docs=["Warehouse 0\nWarehouse inventory ledger zqzqfacet0."],
                )

                def _run_scan() -> tuple[list[Any], float | None, bool, bool]:
                    idx_h, sr_h, top5_h, _, _ = yrt.recall_core_sync(rt, "Zirconium alpha", top_k=5, include_wiki=False)
                    idx_g, sr_g, top5_g, _, _ = yrt.recall_core_sync(
                        rt, "Warehouse inventory", top_k=5, include_wiki=False
                    )
                    hit_trig = ywiki.should_queue_scout(sr_h, top5_h, query="Zirconium alpha", index=idx_h)
                    gap_trig = ywiki.should_queue_scout(sr_g, top5_g, query="Warehouse inventory", index=idx_g)
                    active, r5 = scan_split_scout_candidates(rt, [ex_hit, ex_gap])
                    return active, r5, hit_trig, gap_trig

                active, r5, hit_trig, gap_trig = await asyncio.to_thread(_run_scan)
                assert not hit_trig
                assert gap_trig
                assert r5 == pytest.approx(1.0)
                assert [ex.question for ex, *_ in active] == ["Warehouse inventory"]

        asyncio.run(_check_scout_gate())


def test_optimize_dspy_locks_and_redacted_failure_status(tmp_path: Path) -> None:
    corpus = [
        {"idx": "d1", "title": "Apollo", "text": "Neil Armstrong commanded Apollo 11."},
        {"idx": "d2", "title": "Voyager", "text": "Voyager 1 entered interstellar space."},
    ]
    questions = [
        {
            "question": "Who commanded Apollo 11?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo\nNeil Armstrong commanded Apollo 11."],
        },
        {
            "question": "What entered interstellar space?",
            "answer": "Voyager 1",
            "gold_docs": ["Voyager\nVoyager 1 entered interstellar space."],
        },
    ]
    ws = tmp_path / "ws"
    ws.mkdir()
    bundle = make_sample_bundle(tmp_path / "sb", "sample", corpus, questions)
    named_bundle = prepare_sharded_dataset_bundle(
        "hotpotqa", corpus, questions, ws / "outputs" / "datasets", sharded=False
    )

    secret = "secret-token-123"
    cfg = YawConfig(workspace_root=ws, api_key=secret, chunk_size=240, chunk_overlap=0, min_chunk_size=20)

    # Path, dataset ref, and slice-size guards
    with pytest.raises(YawRuntimeError, match="must not be None") as exc_null_path:
        require_path(None, "db_path")
    assert exc_null_path.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="At least one dataset") as exc_empty_ds:
        _resolve_dataset_refs(ws, [], query_offset=10, max_queries=2)
    assert exc_empty_ds.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="yielded < 2 questions") as exc_tiny:
        optimize_dspy(cfg, datasets=str(bundle.root), max_queries=1, query_offset=0)
    assert exc_tiny.value.code == "INVALID_INPUT"
    # Named dataset bundle under ws/outputs/datasets/<canonical> resolves cleanly
    resolved_refs = _resolve_dataset_refs(ws, ["hotpotqa"], query_offset=10, max_queries=2)
    assert len(resolved_refs) == 1 and resolved_refs[0].bundle.root == named_bundle.root

    # 1. Pre-running held-out validation must NOT write dspy_status.json
    dspy_cfg = cfg.for_optimization()
    assert dspy_cfg.lock_path is not None and dspy_cfg.db_path is not None
    dspy_status = dspy_cfg.db_path.parent / "dspy_status.json"
    with pytest.raises(YawRuntimeError, match="held-out"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=0)
    assert not dspy_status.exists()

    # 2. Lock contention raises BUSY without writing failed status
    dspy_cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dspy_cfg.lock_path), timeout=0), pytest.raises(YawRuntimeError, match="BUSY"):
        optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            embed_fn=lambda ts: np.ones((len(ts), 8), dtype=np.float32),
        )
    assert not dspy_status.exists()

    # 3. Post-running failure in optimize_dspy writes failed + redacted error (secret stripped)
    def _fail_on_doc_embed(texts: list[str]) -> NDArray[np.float32]:
        if texts == ["dimension probe"]:
            return np.ones((1, 8), dtype=np.float32)
        raise RuntimeError(f"boom {secret}")

    with pytest.raises(Exception, match=secret):
        optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_fail_on_doc_embed,
        )
    st_dspy = json.loads(dspy_status.read_text(encoding="utf-8"))
    assert st_dspy["state"] == "failed"
    assert st_dspy["pid"] is None
    assert secret not in st_dspy["error"]
    assert "[REDACTED]" in st_dspy["error"]


_SPACE_ANSWERS = {
    "Apollo": "Neil Armstrong",
    "Voyager": "August 2012",
    "Hubble": "1990",
    "Cassini": "2017",
}


def _space_scout_card_reply(
    payload: dict[str, Any], tool_names: set[str], blob: str
) -> tuple[int, dict[str, Any] | str]:
    cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
    cid = cids[0] if cids else "1"
    card = {
        "slug": f"bridge-note-{cid}",
        "pref_label": "Apollo 11",
        "scope": "Apollo 11 lunar flight bridge.",
        "alt_labels": "lunar mission, armstrong flight",
        "kind": "concept",
        "body": f"Synthesized reference [chunk_id={cid}].",
    }
    if tool_names:
        return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
    if "response_format" in payload:
        return 200, json.dumps(card)
    return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])


def _build_space_runner_callbacks() -> tuple[Any, Any, set[str], list[float | None]]:
    topics = (("apollo", "armstrong"), ("voyager", "interstellar"), ("hubble", "discovery"), ("cassini", "saturn"))
    stat_lock = threading.Lock()
    tools_used: set[str] = set()
    reflection_temps: list[float | None] = []

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=16, topics=topics, weight=2.0, noise_scale=0.05)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        blob = json.dumps(msgs)
        if not tool_names and "examples_with_feedback" in blob:
            with stat_lock:
                reflection_temps.append(payload.get("temperature"))
            return 200, json.dumps({"new_instruction": "Search and cite [chunk_id=<int>]."})
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            return _space_scout_card_reply(payload, tool_names, blob)
        if not any(m.get("role") == "tool" for m in msgs):
            kw = next((k for k in _SPACE_ANSWERS if k in blob), "Apollo")
            with stat_lock:
                tools_used.update({"search_passages", "lexical_grep"})
            return 200, tool_reply(
                "Query vector and lexical tools",
                [
                    {"name": "search_passages", "args": {"query": kw, "top_k": 2}},
                    {"name": "lexical_grep", "args": {"query": kw, "top_k": 2}},
                ],
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        ans = next((v for k, v in _SPACE_ANSWERS.items() if k in blob), "2017")
        return 200, tool_reply(
            "Submit cited answer", [{"name": "submit", "args": {"answer": f"{ans} [chunk_id={cids[0]}]"}}]
        )

    return _embed, _responder, tools_used, reflection_temps


def test_optimize_dspy_multithreaded_uses_per_call_readonly_sqlite(tmp_path: Path, space_bundle: DatasetBundle) -> None:
    _embed, _responder, tools_used, reflection_temps = _build_space_runner_callbacks()
    with wire_opt_server(_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        lm_cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        audit = optimize_dspy(
            lm_cfg,
            datasets=str(space_bundle.root),
            threads=4,
            max_metric_calls=4,
            max_queries=4,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )

    assert audit["train_size"] == 3 and audit["val_size"] == 1
    assert {"search_passages", "lexical_grep"} <= tools_used
    assert reflection_temps and all(t == 1.0 for t in reflection_temps)
    opt_db = lm_cfg.for_optimization().db_path
    assert opt_db is not None
    opt_dir = opt_db.parent
    assert not (opt_dir / "dspy_corpus").exists()
    assert (opt_dir / "optimize_program.json").is_file()
    audit_path = opt_dir / "dspy_gepa_audit.json"
    assert audit_path.is_file()
    audit_disk = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_disk["agent_mode"] == "react"
    assert audit_disk["max_iters"] == lm_cfg.react_max_iters
    assert audit_disk["wiki_root"] == str((opt_dir / "optimize_wiki").resolve())
    status_data = json.loads((opt_dir / "dspy_status.json").read_text(encoding="utf-8"))
    assert status_data["state"] == "completed"


def test_optimize_dspy_second_fresh_run_wipes_prior_artifacts(tmp_path: Path, space_bundle: DatasetBundle) -> None:
    _embed, _responder, _, _ = _build_space_runner_callbacks()
    with wire_opt_server(_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        lm_cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        optimize_dspy(
            lm_cfg,
            datasets=str(space_bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )
        audit_fresh = optimize_dspy(
            lm_cfg,
            datasets=str(space_bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )
        assert audit_fresh["train_size"] == 1 and audit_fresh["val_size"] == 1


def test_optimize_dspy_fresh_preserves_live_wiki_and_coco_state(tmp_path: Path) -> None:
    corpus = [{"idx": f"d{i}", "title": f"Doc {i}", "text": f"Fact {i} in document {i}."} for i in range(4)]
    questions = [
        {
            "question": f"What is fact {i}?",
            "answer": f"Fact {i}",
            "gold_docs": [f"Doc {i}\nFact {i} in document {i}."],
        }
        for i in range(4)
    ]
    bundle = make_sample_bundle(tmp_path, "enterprise_rag_bench_dev", corpus, questions)

    ws = tmp_path / "ws"
    ws.mkdir()
    live_wiki = ws / ".yaw" / "wiki"
    live_raw = ws / ".yaw" / "raw"
    live_wiki.mkdir(parents=True)
    live_raw.mkdir(parents=True)
    live_card = live_wiki / "live-card.md"
    live_raw_note = live_raw / "live-raw.md"
    live_card.write_text("# Live Card\nPreserved across fresh optimization.\n", encoding="utf-8")
    live_raw_note.write_text("# Live Raw\nPreserved raw note.\n", encoding="utf-8")

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=8, topics=(), noise_scale=0.1)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not tool_names and "examples_with_feedback" in json.dumps(msgs):
            return 200, json.dumps({"new_instruction": "Cite chunks."})
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
            cid = cids[0] if cids else "1"
            card = {
                "slug": f"opt-bridge-{cid}",
                "pref_label": "Doc 0",
                "scope": "Fact zero reference.",
                "alt_labels": "fact zero",
                "kind": "concept",
                "body": f"Fact note [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Fact", "top_k": 1}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        cid = cids[0] if cids else "1"
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Fact 0 [chunk_id={cid}]"}}])

    with wire_opt_server(_responder) as (base_url, _):
        cfg = YawConfig(
            workspace_root=ws,
            wiki_root=Path(".yaw/wiki"),
            raw_root=Path(".yaw/raw"),
            base_url=base_url,
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        assert cfg.state_dir is not None
        live_lmdb_root = resolve_coco_state_root(cfg.state_dir)
        live_lmdb_root.mkdir(parents=True, exist_ok=True)
        live_lmdb_marker = live_lmdb_root / "live.mdb"
        live_lmdb_marker.write_bytes(b"live-lmdb")

        opt_cfg = cfg.for_optimization()
        assert opt_cfg.state_dir is not None
        assert resolve_coco_state_root(opt_cfg.state_dir) != live_lmdb_root

        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
        )

    assert live_card.read_text(encoding="utf-8") == "# Live Card\nPreserved across fresh optimization.\n"
    assert live_raw_note.read_text(encoding="utf-8") == "# Live Raw\nPreserved raw note.\n"
    assert live_lmdb_marker.read_bytes() == b"live-lmdb"
    assert audit["wiki_root"] == str((ws / ".yaw" / "optimize_wiki").resolve())
    assert (ws / ".yaw" / "optimize_coco" / "coco_lmdb").is_dir()


def test_optimize_dspy_erb_dev_partition_split_and_db_override_wiki_root(tmp_path: Path) -> None:
    corpus = [{"idx": f"d{i}", "title": f"Doc {i}", "text": f"Fact {i} in document {i}."} for i in range(6)]
    questions = [
        {
            "question": f"What is fact {i}?",
            "answer": f"Fact {i}",
            "gold_docs": [f"Doc {i % 6}\nFact {i % 6} in document {i % 6}."],
        }
        for i in range(162)
    ]
    bundle = make_sample_bundle(tmp_path, "enterprise_rag_bench_dev", corpus, questions)

    ws = tmp_path / "ws"
    ws.mkdir()
    wiki_dir = tmp_path / "wiki_cards"
    wiki_dir.mkdir()
    (wiki_dir / "note.md").write_text("# Note Card\nWikiCardUniqueToken42 helps answer questions.\n", encoding="utf-8")
    custom_db = ws / "custom_opt" / "optimize_yaw_exp1.db"

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=8, topics=(), noise_scale=0.1)

    wiki_hits: list[str] = []

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not tool_names and "examples_with_feedback" in json.dumps(msgs):
            return 200, json.dumps({"new_instruction": "Cite chunks."})
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            blob = json.dumps(msgs)
            cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
            cid = cids[0] if cids else "1"
            card = {
                "slug": f"erb-bridge-{cid}",
                "pref_label": "Doc 0",
                "scope": "Fact zero ERB note.",
                "alt_labels": "fact zero, erb bridge",
                "kind": "concept",
                "body": f"Fact note [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            return 200, tool_reply(
                "Grep wiki card", [{"name": "lexical_grep", "args": {"query": "WikiCardUniqueToken42", "top_k": 1}}]
            )
        blob = json.dumps(msgs)
        if "WikiCardUniqueToken42" in blob:
            wiki_hits.append(blob)
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Fact 0{cite}"}}])

    with wire_opt_server(_responder) as (base_url, _):
        lm_cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            lm_cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=162,
            query_offset=0,
            threads=4,
            fresh=True,
            db_override=custom_db,
            wiki_root=wiki_dir,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )

    assert audit["train_size"] == 135
    assert audit["val_size"] == 27
    assert audit["agent_mode"] == "react"
    assert audit["max_iters"] == 3
    assert audit["wiki_root"] == str(wiki_dir.resolve())
    assert (wiki_dir / "note.md").is_file()
    assert wiki_hits
    assert custom_db.is_file()
    assert (custom_db.parent / "optimize_program_exp1.json").is_file()
    assert (custom_db.parent / "optimize_status_exp1.json").is_file()
    disk_audit = json.loads((custom_db.parent / "dspy_gepa_audit.json").read_text(encoding="utf-8"))
    assert disk_audit == audit


def _seed_default_mix_bundles(ds_root: Path) -> None:
    erb_docs = [{"idx": f"ed{i}", "title": f"ERB Doc {i}", "text": f"ERB body {i}."} for i in range(10)]
    erb_qs = [
        {
            "id": f"eq_{i}",
            "question": f"ERB question {i}?",
            "answer": f"ERB answer {i}",
            "question_type": "Basic",
            "expected_doc_ids": [f"ed{i % 10}"],
            "split": "train" if i < 135 else "val",
        }
        for i in range(162)
    ]
    prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", erb_docs, erb_qs, ds_root, sharded=False)

    for ds_name in ("musique", "nq", "popqa", "hotpotqa", "2wikimultihopqa"):
        docs = [{"idx": f"{ds_name}_hub", "title": f"{ds_name} Hub", "text": f"Shared hub for {ds_name}."}]
        docs.extend(
            {"idx": f"{ds_name}_d{i}", "title": f"{ds_name} Title {i}", "text": f"Singleton body {i} for {ds_name}."}
            for i in range(2, 12)
        )
        qs: list[dict[str, Any]] = [
            {
                "question": f"{ds_name} hub q{i}?",
                "answer": "Hub ans",
                "paragraphs": [
                    {"title": f"{ds_name} Hub", "text": f"Shared hub for {ds_name}.", "is_supporting": True}
                ],
            }
            for i in range(2)
        ]
        qs.extend(
            {
                "question": f"{ds_name} singleton q{i}?",
                "answer": f"Ans {i}",
                "paragraphs": [
                    {
                        "title": f"{ds_name} Title {i}",
                        "text": f"Singleton body {i} for {ds_name}.",
                        "is_supporting": True,
                    }
                ],
            }
            for i in range(2, 12)
        )
        prepare_sharded_dataset_bundle(ds_name, docs, qs, ds_root, sharded=False)

    nqa_docs = [{"idx": f"s{st}_0", "title": f"Story {st}", "text": f"Story {st} text."} for st in range(10)]
    nqa_qs = [
        {"question": f"NQA s{st} q{k}?", "answer": f"NQA ans {st}", "document": {"id": f"s{st}"}}
        for st in range(10)
        for k in range(6)
    ]
    prepare_sharded_dataset_bundle("narrativeqa", nqa_docs, nqa_qs, ds_root, sharded=False)


def test_optimize_dspy_disjoint_default_mix_165_plus_33_and_singletons(tmp_path: Path) -> None:
    ds_root = tmp_path / "outputs" / "datasets"
    ds_root.mkdir(parents=True)
    _seed_default_mix_bundles(ds_root)

    refs = _resolve_dataset_refs(tmp_path, list(DEFAULT_GEPA_DATASETS), query_offset=0, max_queries=162)
    loaded = [_load_slice(r) for r in refs]
    trainset, valset = _build_train_val_splits(loaded)
    assert len(trainset) == 165
    assert len(valset) == 33
    assert len(trainset) + len(valset) == 198

    nqa_ref = next(r for r in refs if r.canonical == "narrativeqa")
    nqa_doc_ids = next(doc_ids for r, (doc_ids, _, _, _, _) in zip(refs, loaded, strict=True) if r is nqa_ref)
    assert set(nqa_doc_ids) == {"s0_0", "s1_0"}

    for ds_name in ("musique", "nq", "popqa", "hotpotqa", "2wikimultihopqa"):
        ref = next(r for r in refs if r.canonical == ds_name)
        tr_idx, va_idx = select_disjoint_dev_indices(ref.bundle, train_count=5, val_count=1)
        assert tr_idx == [2, 3, 4, 5, 6]
        assert va_idx == [7]

    slice_refs = _resolve_dataset_refs(
        tmp_path, ["hotpotqa@disjoint:2:1", "popqa:disjoint:2:1", "musique:10:2"], query_offset=0, max_queries=5
    )
    slice_loaded = [_load_slice(r) for r in slice_refs]
    s_tr, s_va = _build_train_val_splits(slice_loaded)
    assert len(s_tr) == 5 and len(s_va) == 3
