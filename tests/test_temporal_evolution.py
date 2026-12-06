"""Deterministic Gate 8 live-CocoIndex 3-phase temporal evolution and self-heal test."""

from __future__ import annotations

import asyncio
import functools
import json
import re
from pathlib import Path
from typing import Any

import yaw.runtime as yrt
from tests.wire_replay import make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.wiki import create_lm, lint_wiki, write_raw_note

_TOPICS = (("uneven", "prompt", "lengths", "padding"), ("continuous", "batching"), ("glacier", "fjord"))


async def _sync_barrier(rt: Any, min_gen: int) -> None:
    evt = asyncio.Event()
    rt.reconcile_waiters.add(evt)
    try:
        while rt.index_generation <= min_gen:
            evt.clear()
            if rt.index_generation <= min_gen:
                await asyncio.wait_for(evt.wait(), timeout=15.0)
    finally:
        rt.reconcile_waiters.discard(evt)


def _chat(_turn: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    blob = json.dumps(req.get("messages", []))
    m_t = re.search(r"\[chunk_id=(\d+)\]\s+\(target\.md:", blob)
    cids = list(dict.fromkeys(int(x) for x in re.findall(r"\[chunk_id=(\d+)\]\s+\((?!wiki:)[^)]+\)", blob)))
    assert m_t is not None and len(cids) >= 2
    t_cid = int(m_t.group(1))
    other = next(c for c in cids if c != t_cid)
    cap = "128-slot limit" if "128-slot limit" in blob else "64-slot limit"
    args = {
        "slug": "bridge-card",
        "pref_label": "Continuous Batching Bridge",
        "scope": "Iteration scheduling cap bridge.",
        "alt_labels": "uneven prompt lengths padding",
        "kind": "concept",
        "body": f"Solves uneven prompt lengths padding ({cap}) [chunk_id={t_cid}] [chunk_id={other}].",
    }
    return 200, tool_reply("Submit", [{"name": "submit", "args": args}])


def test_temporal_evolution_bridge_drift_and_self_heal(tmp_path: Path) -> None:
    srv, state = start_wire_replay_server(chat_responder=_chat)
    try:
        kw: dict[str, Any] = {"chunk_size": 200, "chunk_overlap": 0, "min_chunk_size": 20}
        cfg = make_test_config(
            tmp_path, base_url=state["base_url"], wiki_root=tmp_path / "w", raw_root=tmp_path / "r", **kw
        )
        assert cfg.corpus_root and cfg.wiki_root and cfg.raw_root
        cfg.corpus_root.mkdir(parents=True)
        t_path = cfg.corpus_root / "target.md"
        t_path.write_text("# Continuous Batching\nIteration scheduling uses 64-slot limit.\n", encoding="utf-8")
        notes = (
            "Uneven prompt note 0.",
            "Uneven prompt note 1.",
            "Uneven lengths note 2.",
            "Uneven lengths glacier fjord note 3.",
            "Uneven glacier fjord prompt note 4.",
            "Uneven glacier fjord lengths note 5.",
        )
        for i, txt in enumerate(notes):
            (cfg.corpus_root / f"d_{i}.md").write_text(f"# Static Waste {i}\n{txt}\n", encoding="utf-8")
        for i in range(2):
            (cfg.corpus_root / f"p_{i}.md").write_text(
                f"# Pad {i}\nStatic padding lengths glacier fjord {i}.\n", encoding="utf-8"
            )
        write_raw_note(cfg.raw_root, "session-log", "Session Log", "Glacier fjord baseline.")
        emb = functools.partial(topic_embed, dim=32, topics=_TOPICS, weight=3.0, noise_scale=0.002)

        async def _run() -> None:
            async with yrt.runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=emb, lm=create_lm(cfg)) as rt:
                q = "uneven prompt lengths padding"
                p0 = await yrt.arecall_payload(rt, q, top_k=5)
                assert "target.md" not in [r["source"]["rel_posix_path"] for r in p0["results"]]
                assert p0.get("card_queued") is True and await yrt.wait_for_scout_idle(rt, timeout=20.0)
                p1 = await yrt.arecall_payload(rt, q, top_k=5)
                idx_p1 = yrt.get_retrieval_index(rt)
                t_cid = next(
                    int(idx_p1.chunk_ids[i]) for i in range(idx_p1.size) if idx_p1.rel_path_at(i) == "target.md"
                )
                assert "wiki:bridge-card.md" in [r["source"]["rel_posix_path"] for r in p1["results"]]
                assert any(r["source"]["rel_posix_path"] == "target.md" for r in p1["results"]) or any(
                    int(n["chunk_id"]) == t_cid for n in p1.get("next", [])
                )
                assert any(lk["kind"] == "cite" and int(lk["dst"]) == t_cid for lk in p1.get("links", []))
                gen1 = rt.index_generation
                t_path.write_text(
                    "# Continuous Batching\nIteration scheduling uses 128-slot limit.\n", encoding="utf-8"
                )
                await _sync_barrier(rt, gen1)
                gen2 = rt.index_generation
                await yrt.write_raw_and_sync(
                    rt, slug="session-log", title="Session Log", body="Updated 128-slot limit."
                )
                await _sync_barrier(rt, gen2)
                idx = yrt.get_retrieval_index(rt)
                w_cid = next(
                    int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "wiki:bridge-card.md"
                )
                drifted = (await yrt.aread_chunk_payload(rt, w_cid))["results"][0]
                assert drifted.get("stale") is True and drifted["text"] == ""
                p_drift = await yrt.arecall_payload(rt, q, top_k=5, allow_scout=False)
                assert all("64-slot limit" not in r["text"] for r in p_drift["results"])
                assert any(i.code == "STALE_SOURCE" for i in lint_wiki(cfg).issues)
                assert "bridge-card.md" in (await yrt.aheal_stale_wiki(rt, max_cards=5))["queued"]
                assert await yrt.wait_for_scout_idle(rt, timeout=20.0) and lint_wiki(cfg).ok
                p_heal = await yrt.arecall_payload(rt, q, top_k=5, allow_scout=False)
                assert all("64-slot limit" not in r["text"] for r in p_heal["results"])
                assert any("128-slot limit" in r["text"] for r in p_heal["results"])

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()
