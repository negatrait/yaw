"""Unmocked integration tests for MCP 4+4 tools/resources, staleness, and validation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import httpx2 as httpx
import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ResourceError, ToolError
from mcp.shared.exceptions import MCPError

from tests.mcp_server.mcp_support import _assert_mcp_recall_tool_result, _cfg, _read_json_resource, _read_text_resource
from tests.wire_replay import make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import ChunkPointer, HydratedPassage
from yaw.mcp_server import create_mcp_app
from yaw.runtime import (
    build_recall_payload,
    runtime_lifespan,
)
from yaw.wiki import create_lm


async def _assert_mcp_happy_tools_and_resources(client: Client[Any], secret_key: str) -> tuple[int, int]:
    rec_res = await client.call_tool("recall", {"query": "orbital booster backup", "top_k": 2})
    rec = _assert_mcp_recall_tool_result(rec_res)
    assert isinstance(rec["log_bf"], float) and isinstance(rec["coverage"], float)
    results = rec["results"]
    assert 1 <= len(results) <= 2
    shown_and_next = {r["source"]["rel_posix_path"] for r in results}
    assert shown_and_next <= {"multi.json", "booster_backup.md"}
    assert "multi.json" in shown_and_next or any(n.get("label") == "Booster Manual" for n in rec.get("next", []))
    assert len({r["chunk_id"] for r in results}) == len(results)
    for rank_i, item in enumerate(results, start=1):
        assert item["rank"] == rank_i
        assert type(item["chunk_id"]) is int
        assert isinstance(item["score"], float)
        assert "stale" not in item and "stale_on_disk" not in item
        assert item["content_hash"] == f"sha256:{hashlib.sha256(item['text'].encode('utf-8')).hexdigest()}"
        expected_source_keys = {"rel_posix_path", "start_line", "end_line"}
        if item["source"]["rel_posix_path"].endswith(".md"):
            expected_source_keys.add("title")
        assert set(item["source"]) == expected_source_keys
        if item["source"]["rel_posix_path"].endswith(".md"):
            assert item["source"]["title"] in {"Apollo 11 Mission", "Booster Backup"}

    apollo_rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Apollo 11 commander"}))
    alpha_cid = next(int(r["chunk_id"]) for r in apollo_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md")
    first_cid = int(results[0]["chunk_id"])

    read_res = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": alpha_cid}))
    assert len(read_res["results"]) == 1 and read_res["results"][0]["chunk_id"] == alpha_cid
    exp_res = _assert_mcp_recall_tool_result(await client.call_tool("expand_neighbors", {"chunk_id": first_cid}))
    assert isinstance(exp_res["results"], list)

    st = await _read_json_resource(client, "yaw://status")
    assert st["lifecycle"] == "ready" and st["num_chunks"] >= 7
    assert st["wiki_cards"] == 0 and "optimization" not in st
    assert secret_key not in json.dumps(st)
    chunk_res = await _read_json_resource(client, f"yaw://chunk/{alpha_cid}")
    assert chunk_res["results"][0]["chunk_id"] == alpha_cid

    long_q = "orbital booster " * 80
    assert len(long_q.encode("utf-8")) > 1024
    long_rec = (await client.call_tool("recall", {"query": long_q, "top_k": 2})).data
    assert 1 <= len(long_rec["results"]) <= 2
    return first_cid, alpha_cid


async def _assert_mcp_bad_inputs(client: Client[Any]) -> None:
    bad_calls = (
        ("recall", {"query": "ok", "top_k": True}),
        ("recall", {"query": "ok", "top_k": False}),
        ("recall", {"query": "ok", "top_k": "5"}),
        ("recall", {"query": "ok", "top_k": 5.0}),
        ("recall", {"query": "ok", "top_k": 0}),
        ("recall", {"query": "ok", "top_k": 21}),
        ("recall", {"query": ""}),
        ("recall", {"query": 123}),
        ("recall", {"query": "ok", "extra": 1}),
        ("expand_neighbors", {"chunk_id": 0}),
        ("expand_neighbors", {"chunk_id": -1}),
        ("expand_neighbors", {"chunk_id": True}),
        ("expand_neighbors", {"chunk_id": 1, "top_k": 21}),
        ("read_chunk", {"chunk_id": 0}),
        ("read_chunk", {"chunk_id": -1}),
        ("read_chunk", {"chunk_id": "1"}),
        ("write", {"slug": "", "title": "T", "body": "B"}),
        ("write", {"slug": "ok", "title": "", "body": "B"}),
        ("write", {"slug": "ok", "title": "T", "body": ""}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "kind": ""}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "target": "other"}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [0]}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [-1]}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [True]}),
    )
    for tool_name, bad_args in bad_calls:
        with pytest.raises(ToolError):
            await client.call_tool(tool_name, bad_args)

    ws_calls = (
        ("recall", {"query": "   "}),
        ("expand_neighbors", {"chunk_id": 999999}),
        ("read_chunk", {"chunk_id": 999999}),
        ("write", {"slug": "../escape", "title": "T", "body": "B"}),
        ("write", {"slug": "ok-slug", "title": "   ", "body": "B"}),
        ("write", {"slug": "raw-src", "title": "T", "body": "B", "target": "raw", "source_chunk_ids": [1]}),
    )
    for tool_name, ws_args in ws_calls:
        with pytest.raises(ToolError) as exc_ws:
            await client.call_tool(tool_name, ws_args)
        assert str(exc_ws.value).startswith("[INVALID_INPUT]")

    for bad_uri in (
        "yaw://chunk/abc",
        "yaw://chunk/0",
        "yaw://chunk/-1",
        "yaw://chunk/00",
        "yaw://chunk/01",
        "yaw://chunk/999999",
        "yaw://wiki/missing-card",
    ):
        with pytest.raises((ResourceError, MCPError)):
            await client.read_resource(bad_uri)


async def _assert_mcp_not_ready_and_busy(client: Client[Any], rt: Any, gate_embed: threading.Event) -> None:
    rt.lifecycle = "starting"
    try:
        with pytest.raises(ToolError) as exc_prec:
            await client.call_tool("recall", {"query": "   "})
        assert str(exc_prec.value).startswith("[INVALID_INPUT]")

        for tool_name, bad_args in (
            ("expand_neighbors", {"chunk_id": 0}),
            ("expand_neighbors", {"chunk_id": -1}),
            ("read_chunk", {"chunk_id": 0}),
            ("read_chunk", {"chunk_id": -1}),
            ("write", {"slug": "card", "title": "Card", "body": "Body", "source_chunk_ids": [0]}),
        ):
            with pytest.raises(ToolError) as exc_bad_id:
                await client.call_tool(tool_name, bad_args)
            assert not str(exc_bad_id.value).startswith("[NOT_READY]")

        for bad_uri in ("yaw://chunk/0", "yaw://chunk/-1", "yaw://chunk/00"):
            with pytest.raises((ResourceError, MCPError)) as exc_bad_res:
                await client.read_resource(bad_uri)
            assert "[INVALID_INPUT]" in str(exc_bad_res.value)

        st_starting = await _read_json_resource(client, "yaw://status")
        assert st_starting["lifecycle"] == "starting"

        for tool_name, args in (
            ("recall", {"query": "valid"}),
            ("expand_neighbors", {"chunk_id": 1}),
            ("read_chunk", {"chunk_id": 1}),
            ("write", {"slug": "not-ready", "title": "Title", "body": "Body."}),
        ):
            with pytest.raises(ToolError) as exc_nr:
                await client.call_tool(tool_name, args)
            assert str(exc_nr.value).startswith("[NOT_READY]")
    finally:
        rt.lifecycle = "ready"

    gate_embed.clear()
    busy_task = asyncio.create_task(client.call_tool("recall", {"query": "busy_probe"}))
    await asyncio.sleep(0.1)
    try:
        with pytest.raises(ToolError) as exc_busy:
            await client.call_tool("recall", {"query": "second caller"})
        assert str(exc_busy.value).startswith("[BUSY]")
    finally:
        gate_embed.set()
        await busy_task


async def _assert_mcp_staleness_and_shutdown(client: Client[Any], rt: Any, alpha_file: Path, alpha_cid: int) -> None:
    alpha_file.write_text("# Altered\nDisk text changed after indexing.\n", encoding="utf-8")
    stale_call = await client.call_tool("recall", {"query": "Apollo 11 commander", "top_k": 3})
    stale_rec = _assert_mcp_recall_tool_result(stale_call)
    alpha_hits = [r for r in stale_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md"]
    assert alpha_hits and alpha_hits[0].get("stale") is True and alpha_hits[0]["text"] == ""
    assert "stale_on_disk" not in alpha_hits[0]
    assert alpha_hits[0]["content_hash"] == f"sha256:{hashlib.sha256(b'').hexdigest()}"
    assert "[STALE ON DISK] alpha.md" in getattr(stale_call.content[0], "text", "")

    stale_read = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": alpha_cid}))
    assert stale_read["results"][0].get("stale") is True

    with pytest.raises(ToolError) as exc_cons:
        await client.call_tool("expand_neighbors", {"chunk_id": alpha_cid})
    assert str(exc_cons.value).startswith("[CONSISTENCY_ERROR]")

    with pytest.raises(ToolError) as exc_wiki_cons:
        await client.call_tool(
            "write",
            {"slug": "stale-ref", "title": "Stale Ref", "body": "Body.", "source_chunk_ids": [alpha_cid]},
        )
    assert str(exc_wiki_cons.value).startswith("[CONSISTENCY_ERROR]")

    rt.stop_event.set()
    rt.lifecycle = "stopped"
    for tool_name, args in (
        ("recall", {"query": "after close"}),
        ("expand_neighbors", {"chunk_id": alpha_cid}),
        ("read_chunk", {"chunk_id": alpha_cid}),
        ("write", {"slug": "after-close", "title": "Closed", "body": "Body."}),
    ):
        with pytest.raises(ToolError) as exc_sd:
            await client.call_tool(tool_name, args)
        assert str(exc_sd.value).startswith("[SHUTTING_DOWN]")


def test_four_tools_four_resources_staleness_and_mcp_error_codes(tmp_path: Path) -> None:
    secret_key = "super-secret-mcp-token"
    cfg = _cfg(
        tmp_path / "tools",
        wiki_root=tmp_path / "tools" / "wiki",
        api_key=secret_key,
        queue_maxsize=1,
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    alpha_file = cfg.corpus_root / "alpha.md"
    alpha_file.write_text(
        "# Apollo 11 Mission\nNeil Armstrong served as the Apollo 11 Lunar Module commander.\n",
        encoding="utf-8",
    )
    multi_text = "\n\n".join(
        f"Stage {k}: " + " ".join(f"Orbital booster valve item {k}_{j}." for j in range(1, 6)) for k in range(1, 8)
    )
    (cfg.corpus_root / "multi.json").write_text(
        json.dumps({"title": "Booster Manual", "text": multi_text}),
        encoding="utf-8",
    )
    (cfg.corpus_root / "booster_backup.md").write_text(
        "# Booster Backup\nOrbital booster backup valve specification for emergency shutoff.\n",
        encoding="utf-8",
    )

    gate_embed = threading.Event()
    gate_embed.set()

    def embed_fn(texts: list[str]) -> np.ndarray:
        if any("busy_probe" in t for t in texts):
            gate_embed.wait(timeout=5.0)
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=embed_fn, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                _first_cid, alpha_cid = await _assert_mcp_happy_tools_and_resources(client, secret_key)
                await _assert_mcp_bad_inputs(client)
                await _assert_mcp_not_ready_and_busy(client, rt, gate_embed)
                await _assert_mcp_staleness_and_shutdown(client, rt, alpha_file, alpha_cid)

    try:
        asyncio.run(_run())
    finally:
        gate_embed.set()

    e_cfg = _cfg(tmp_path / "empty_tool", wiki_root=tmp_path / "empty_tool" / "wiki", qa_model="")
    assert e_cfg.corpus_root is not None and e_cfg.wiki_root is not None
    e_cfg.corpus_root.mkdir(parents=True)
    e_cfg.wiki_root.mkdir(parents=True)

    async def _empty_checks() -> None:
        async with runtime_lifespan(e_cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt_e:
            mcp_e, _ = create_mcp_app(rt=rt_e)
            async with Client(mcp_e) as client:
                empty_call = await client.call_tool("recall", {"query": "Anything?"})
                empty_rec = _assert_mcp_recall_tool_result(empty_call, expected_text="No matching passages found.")
                assert empty_rec == {"results": []}
                assert await _read_json_resource(client, "yaw://wiki") == []
                with pytest.raises(ToolError) as exc_e:
                    await client.call_tool("read_chunk", {"chunk_id": 1})
                assert str(exc_e.value).startswith("[INVALID_INPUT]")

    asyncio.run(_empty_checks())


def _setup_wiki_mcp_cfg(base_dir: Path) -> Any:
    cfg = _cfg(
        base_dir,
        wiki_root=base_dir / "wiki",
        raw_root=base_dir / "raw",
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)
    (cfg.corpus_root / "notes.md").write_text(
        "# Corpus Notes\nCorpus notes track helium thruster baseline calibration.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "alpha.md").write_text(
        "# Apollo 11\nNeil Armstrong commanded Apollo 11 lunar descent.\n",
        encoding="utf-8",
    )
    return cfg


def test_mcp_write_wiki_and_read_resources_roundtrip(tmp_path: Path) -> None:
    cfg = _setup_wiki_mcp_cfg(tmp_path / "wiki_mcp_rw")

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                apollo_rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Apollo 11"}))
                apollo_cid = next(
                    int(r["chunk_id"]) for r in apollo_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md"
                )
                write_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "notes",
                            "title": "Wiki Notes",
                            "body": "Synthesized tungsten bridge citing [[alpha.md]] and Apollo 11.",
                            "source_chunk_ids": [apollo_cid],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert write_res["changed"] is True
                assert write_res["synced"] is True
                assert write_res["card_queued"] is False
                assert write_res["rel_path"] == "wiki:notes.md"

                entries = await _read_json_resource(client, "yaw://wiki")
                assert len(entries) == 1 and entries[0]["slug"] == "notes" and entries[0]["title"] == "Wiki Notes"
                card_md = await _read_text_resource(client, "yaw://wiki/notes")
                assert "# Wiki Notes" in card_md and "tungsten bridge" in card_md and "rel_path: alpha.md" in card_md

                wiki_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "tungsten bridge", "top_k": 5})
                )
                corpus_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "helium thruster", "top_k": 5})
                )
                assert any(r["source"]["rel_posix_path"] == "wiki:notes.md" for r in wiki_rec["results"])
                assert any(r["source"]["rel_posix_path"] == "notes.md" for r in corpus_rec["results"])

                wiki_cid = next(
                    int(r["chunk_id"]) for r in wiki_rec["results"] if r["source"]["rel_posix_path"] == "wiki:notes.md"
                )
                read_wiki = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": wiki_cid}))
                assert read_wiki["results"][0]["source"]["rel_posix_path"] == "wiki:notes.md"
                res_chunk = await _read_json_resource(client, f"yaw://chunk/{wiki_cid}")
                assert res_chunk["results"][0]["chunk_id"] == wiki_cid

                neighbors = _assert_mcp_recall_tool_result(
                    await client.call_tool("expand_neighbors", {"chunk_id": wiki_cid, "top_k": 4})
                )
                assert any(r["source"]["rel_posix_path"] == "alpha.md" for r in neighbors["results"])

    asyncio.run(_run())


def test_mcp_write_raw_isolates_from_wiki_and_recalls(tmp_path: Path) -> None:
    cfg = _setup_wiki_mcp_cfg(tmp_path / "wiki_mcp_raw")
    assert cfg.wiki_root is not None and cfg.raw_root is not None
    wiki_root, raw_root = cfg.wiki_root, cfg.raw_root

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                raw_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "sessions/conv-raw",
                            "title": "Raw Session Note",
                            "body": "Captured orbital cryo telemetry baseline.",
                            "target": "raw",
                            "kind": "session",
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert raw_res["changed"] is True
                assert raw_res["synced"] is True
                assert raw_res["card_queued"] is False
                assert raw_res["rel_path"] == "raw:sessions/conv-raw.md"
                assert (raw_root / "sessions" / "conv-raw.md").is_file()
                assert not (wiki_root / "sessions" / "conv-raw.md").exists()

                raw_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "orbital cryo telemetry baseline", "top_k": 5})
                )
                assert any(r["source"]["rel_posix_path"] == "raw:sessions/conv-raw.md" for r in raw_rec["results"])

    asyncio.run(_run())


def test_mcp_write_nested_wiki_and_lazy_staleness(tmp_path: Path) -> None:
    cfg = _setup_wiki_mcp_cfg(tmp_path / "wiki_mcp_nested")
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                apollo_rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Apollo 11"}))
                apollo_cid = next(
                    int(r["chunk_id"]) for r in apollo_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md"
                )
                await client.call_tool(
                    "write",
                    {
                        "slug": "notes",
                        "title": "Wiki Notes",
                        "body": "Synthesized tungsten bridge citing [[alpha.md]] and Apollo 11.",
                        "source_chunk_ids": [apollo_cid],
                        "wait_for_sync": True,
                    },
                )
                nested_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "topic/rover-notes",
                            "title": "Rover Notes",
                            "body": "Nested rover battery note citing Apollo 11.",
                            "source_chunk_ids": [apollo_cid],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert nested_res["slug"] == "topic/rover-notes"
                assert nested_res["synced"] is True
                nested_md = await _read_text_resource(client, "yaw://wiki/topic/rover-notes")
                assert "# Rover Notes" in nested_md and "Nested rover battery note" in nested_md
                listed_slugs = {entry["slug"] for entry in await _read_json_resource(client, "yaw://wiki")}
                assert listed_slugs == {"notes", "topic/rover-notes"}

                wiki_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "tungsten bridge", "top_k": 5})
                )
                wiki_cid = next(
                    int(r["chunk_id"]) for r in wiki_rec["results"] if r["source"]["rel_posix_path"] == "wiki:notes.md"
                )
                (corpus_root / "alpha.md").write_text(
                    "# Apollo 11\nSource drifted after wiki card synthesis.\n", encoding="utf-8"
                )
                drifted_recall = await client.call_tool("recall", {"query": "tungsten bridge", "top_k": 5})
                drifted_rec = _assert_mcp_recall_tool_result(drifted_recall)
                drifted_hits = [r for r in drifted_rec["results"] if r["source"]["rel_posix_path"] == "wiki:notes.md"]
                assert drifted_hits and drifted_hits[0].get("stale") is True and drifted_hits[0]["text"] == ""
                assert "[STALE ON DISK] wiki:notes.md" in getattr(drifted_recall.content[0], "text", "")
                drifted_read = _assert_mcp_recall_tool_result(
                    await client.call_tool("read_chunk", {"chunk_id": wiki_cid})
                )
                assert drifted_read["results"][0].get("stale") is True and drifted_read["results"][0]["text"] == ""

    asyncio.run(_run())


def test_mcp_wiki_resource_traversal_and_malformed_yaml_errors(tmp_path: Path) -> None:
    cfg = _setup_wiki_mcp_cfg(tmp_path / "wiki_mcp_err")
    assert cfg.wiki_root is not None
    wiki_root = cfg.wiki_root

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                for bad_uri in (
                    "yaw://wiki/../secret",
                    "yaw://wiki/%2e%2e%2fsecret",
                    "yaw://wiki/topic/%2e%2e/secret",
                ):
                    with pytest.raises((ResourceError, MCPError)):
                        await client.read_resource(bad_uri)

                (wiki_root / "malformed.md").write_text("---\nkind: [unterminated\n---\n\n# Bad\n", encoding="utf-8")
                with pytest.raises((ResourceError, MCPError)) as exc_bad_yaml:
                    await client.read_resource("yaw://wiki")
                assert "[CONSISTENCY_ERROR]" in str(exc_bad_yaml.value)

    asyncio.run(_run())


def test_mcp_recall_tool_result_next_links_sparse_and_byte_budget(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path / "slip_mcp",
        chunk_size=600,
        chunk_overlap=20,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    pad = 'Detailed engineering telemetry log with "quoted" fields and newline records.\n'
    (cfg.corpus_root / "source.md").write_text(
        f"# Source Hub\nSource Hub cites Target Node using quantumflux alpha and orbital booster.\n{pad * 2}",
        encoding="utf-8",
    )
    (cfg.corpus_root / "target.md").write_text(
        f"# Target Node\nTarget Node evaluates quantumflux alpha alongside orbital booster calibration.\n{pad * 2}",
        encoding="utf-8",
    )
    for k in range(4):
        (cfg.corpus_root / f"extra_{k}.md").write_text(
            f"# Extra {k}\nExtra {k} logs orbital booster valve baseline {k}.\n{pad}",
            encoding="utf-8",
        )

    titled_payload = build_recall_payload(
        (
            HydratedPassage(
                pointer=ChunkPointer(
                    chunk_id=11,
                    rel_path="titled.md",
                    source_hash="abc",
                    start_line=1,
                    end_line=2,
                    char_start=0,
                    char_end=10,
                    title="Titled Section",
                ),
                score=0.9,
                text="body",
                stale_on_disk=False,
            ),
        )
    )
    assert titled_payload["results"][0]["source"]["title"] == "Titled Section"
    assert "stale" not in titled_payload["results"][0]

    async def _verify() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
        ) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                q = "orbital booster quantumflux alpha"
                call_res = await client.call_tool("recall", {"query": q, "top_k": 2})
                rec = _assert_mcp_recall_tool_result(call_res)
                rec_text = getattr(call_res.content[0], "text", "")
                assert len(rec["next"]) == 3 and "next: " in rec_text
                kinds = {lnk["kind"] for lnk in rec["links"]}
                assert {"cite", "pmi"} <= kinds and "links: " in rec_text
                for item in rec["results"]:
                    assert "stale" not in item and "stale_on_disk" not in item
                    assert item["source"]["title"] in {"Source Hub", "Target Node", *(f"Extra {k}" for k in range(4))}

                old_json_payload = {
                    "query": q,
                    "top_k": 2,
                    "results": [
                        {
                            "rank": item["rank"],
                            "chunk_id": item["chunk_id"],
                            "score": item["score"],
                            "text": item["text"],
                            "content_hash": item["content_hash"],
                            "stale_on_disk": False,
                            "source": {**item["source"], "title": ""},
                        }
                        for item in rec["results"]
                    ],
                }
                old_bytes = len(json.dumps(old_json_payload).encode("utf-8"))
                new_bytes = len(rec_text.encode("utf-8"))
                assert new_bytes <= 0.85 * old_bytes

    asyncio.run(_verify())


def test_fast_recall_tool_and_internal_heal_route(tmp_path: Path) -> None:
    def chat_responder(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        return 200, tool_reply(
            "Abstain",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "abstain",
                        "pref_label": "Abstain",
                        "scope": "none",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": "ABSTAIN",
                    },
                }
            ],
        )

    stub_srv, state = start_wire_replay_server(chat_responder=chat_responder)
    try:
        cfg = _cfg(
            tmp_path / "heal_ws",
            wiki_root=tmp_path / "heal_ws" / "wiki",
            base_url=state["base_url"],
            chunk_size=400,
            chunk_overlap=0,
            min_chunk_size=10,
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        alpha = cfg.corpus_root / "alpha.md"
        alpha.write_text(
            "# Alpha Spec\nFirst sentence orbital booster valve.\nSecond sentence calibration stage telemetry.\n",
            encoding="utf-8",
        )
        beta = cfg.corpus_root / "beta.md"
        beta.write_text(
            "# Beta Spec\nFirst sentence lunar descent stage.\nSecond sentence cryo valve pressure.\n",
            encoding="utf-8",
        )

        async def _verify() -> None:
            async with runtime_lifespan(
                cfg,
                live=True,
                wait_for_ready=True,
                embed_fn=topic_embed,
                lm=create_lm(cfg),
            ) as rt:
                # Wrap rt.embed_fn to count calls cleanly during queries
                call_counts = {"embed": 0}
                orig_embed = rt.embed_fn

                def counting_embed(texts: list[str]) -> np.ndarray:
                    call_counts["embed"] += 1
                    return orig_embed(texts)

                rt.embed_fn = counting_embed
                mcp, app = create_mcp_app(rt=rt, control_token="heal-tok")
                auth = {"X-Yaw-Control-Token": "heal-tok"}

                async with (
                    Client(mcp) as client,
                    httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:13306") as hc,
                ):
                    tools = {t.name: t for t in await client.list_tools()}
                    recall_props = tools["recall"].input_schema.get("properties", {})
                    assert "fast" in recall_props and str(recall_props["fast"].get("description", "")).strip()
                    assert "max_chars" in recall_props and str(recall_props["max_chars"].get("description", "")).strip()

                    capped_res = await client.call_tool(
                        "recall", {"query": "orbital booster", "top_k": 1, "fast": True, "max_chars": 40}
                    )
                    assert capped_res.data["results"] and len(capped_res.data["results"][0]["text"]) <= 40

                    # Single query-only embed HTTP call regardless of fast; fast=True suppresses Scout queueing
                    call_counts["embed"] = 0
                    fast_res = await client.call_tool(
                        "recall", {"query": "orbital lunar cryo", "top_k": 2, "fast": True}
                    )
                    assert fast_res.data["results"]
                    assert "card_queued" not in fast_res.data
                    assert call_counts["embed"] == 1

                    call_counts["embed"] = 0
                    full_res = await client.call_tool(
                        "recall", {"query": "orbital lunar cryo", "top_k": 2, "fast": False}
                    )
                    assert full_res.data["results"]
                    assert full_res.data["card_queued"] is True
                    assert call_counts["embed"] == 1

                    # /_internal/recall supports fast=True and validates fast is bool
                    r_fast = await hc.post(
                        "/_internal/recall", headers=auth, json={"query": "orbital booster", "fast": True}
                    )
                    assert r_fast.status_code == 200 and r_fast.json()["results"]
                    assert (
                        await hc.post("/_internal/recall", headers=auth, json={"query": "orbital", "fast": "yes"})
                    ).status_code == 400

                    # Write a wiki card citing alpha, then drift alpha on disk
                    cid = int(r_fast.json()["results"][0]["chunk_id"])
                    await client.call_tool(
                        "write",
                        {
                            "slug": "alpha-bridge",
                            "title": "Alpha Bridge",
                            "body": f"Links alpha [chunk_id={cid}].",
                            "source_chunk_ids": [cid],
                            "wait_for_sync": True,
                        },
                    )
                    alpha.write_text(
                        "# Alpha Spec\nUpdated orbital booster calibration valve on disk.\n",
                        encoding="utf-8",
                    )

                    # /_internal/heal auth + input validation + bounded delegation to aheal_stale_wiki
                    assert (await hc.post("/_internal/heal", json={})).status_code == 403
                    for bad_heal in ({"max_cards": 0}, {"max_cards": True}, {"max_cards": None}):
                        assert (await hc.post("/_internal/heal", headers=auth, json=bad_heal)).status_code == 400
                    r_heal = await hc.post("/_internal/heal", headers=auth, json={"max_cards": 5})
                    assert r_heal.status_code == 200
                    heal_data = r_heal.json()
                    assert heal_data["ok"] is False
                    assert "alpha-bridge.md" in heal_data["stale_cards"]
                    assert "alpha-bridge.md" in heal_data["queued"]

        asyncio.run(_verify())
    finally:
        stub_srv.shutdown()
        stub_srv.server_close()


def test_mcp_write_relations_and_validation(tmp_path: Path) -> None:
    from yaw.runtime import get_retrieval_index

    cfg = _cfg(
        tmp_path / "mcp_rel",
        wiki_root=tmp_path / "mcp_rel" / "wiki",
        raw_root=tmp_path / "mcp_rel" / "raw",
        qa_model="",
        chunk_size=400,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)
    (cfg.corpus_root / "spec.md").write_text(
        "# Telemetry Spec\nTelemetry Spec defines 42 bar valve limits.\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Telemetry Spec"}))
                spec_cid = int(rec["results"][0]["chunk_id"])

                # Valid primary-corpus relation on target='wiki' writes YAML relations and emits CitationGraph edge
                w_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "impl-card",
                            "title": "Implementation Card",
                            "body": f"Implements [chunk_id={spec_cid}].",
                            "source_chunk_ids": [spec_cid],
                            "relations": [{"relation": "implements", "chunk_id": spec_cid}],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert w_res["synced"] is True
                card_md = await _read_text_resource(client, "yaw://wiki/impl-card")
                assert "relations:" in card_md and "relation: implements" in card_md and "rel_path: spec.md" in card_md

                idx = get_retrieval_index(rt)
                assert idx.citation_graph is not None
                wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "wiki:impl-card.md")
                spec_di = idx.distinct_paths.index("spec.md")
                assert (
                    spec_di
                    in idx.citation_graph.fx[
                        int(idx.citation_graph.fi[wiki_pos]) : int(idx.citation_graph.fi[wiki_pos + 1])
                    ].tolist()
                )

                # Reject non-empty relations on target='raw'
                with pytest.raises(ToolError) as exc_raw:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "raw-rel",
                            "title": "Raw Rel",
                            "body": "Body.",
                            "target": "raw",
                            "relations": [{"relation": "implements", "chunk_id": spec_cid}],
                        },
                    )
                assert str(exc_raw.value).startswith("[INVALID_INPUT]")

                # Reject relations targeting a wiki: chunk_id
                wiki_cid = int(idx.chunk_ids[wiki_pos])
                with pytest.raises(ToolError) as exc_wiki_target:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "bad-wiki-rel",
                            "title": "Bad Wiki Rel",
                            "body": "Body.",
                            "relations": [{"relation": "supersedes", "chunk_id": wiki_cid}],
                        },
                    )
                assert str(exc_wiki_target.value).startswith("[INVALID_INPUT]")

                # Reject invalid relation type
                with pytest.raises(ToolError) as exc_bad_type:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "bad-type-rel",
                            "title": "Bad Type Rel",
                            "body": "Body.",
                            "relations": [{"relation": "related_to", "chunk_id": spec_cid}],
                        },
                    )
                assert str(exc_bad_type.value).startswith("[INVALID_INPUT]")

    asyncio.run(_run())


def test_status_reports_wiki_cards_and_compact_redacted_optimization(tmp_path: Path) -> None:
    secret_key = "super-secret-opt-status-token"
    cfg = _cfg(
        tmp_path / "status_telemetry",
        wiki_root=tmp_path / "status_telemetry" / "wiki",
        raw_root=tmp_path / "status_telemetry" / "raw",
        api_key=secret_key,
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    wiki_root = cfg.wiki_root
    raw_root = cfg.raw_root
    cfg.corpus_root.mkdir(parents=True)
    wiki_root.mkdir(parents=True)
    raw_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Apollo 11\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")
    opt_status_path = cfg.for_optimization().status_path
    assert opt_status_path is not None

    async def _verify() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, app = create_mcp_app(rt=rt)
            async with (
                Client(mcp) as client,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:13306") as hc,
            ):
                st_init = await _read_json_resource(client, "yaw://status")
                http_init = (await hc.get("/status")).json()
                assert st_init["wiki_cards"] == 0 and http_init["wiki_cards"] == 0
                assert st_init["raw_docs"] == 0 and http_init["raw_docs"] == 0
                assert "optimization" not in st_init and "optimization" not in http_init

                cid = int(
                    (await client.call_tool("recall", {"query": "Apollo 11", "top_k": 1})).data["results"][0][
                        "chunk_id"
                    ]
                )
                await client.call_tool(
                    "write",
                    {
                        "slug": "apollo-note",
                        "title": "Apollo Note",
                        "body": "Grounded summary citing Apollo 11.",
                        "source_chunk_ids": [cid],
                        "wait_for_sync": True,
                    },
                )
                await client.call_tool(
                    "write",
                    {
                        "slug": "apollo-raw",
                        "title": "Apollo Raw Note",
                        "body": "Unstructured raw session capture.",
                        "target": "raw",
                        "kind": "session",
                        "wait_for_sync": True,
                    },
                )
                st_wiki = await _read_json_resource(client, "yaw://status")
                http_wiki = (await hc.get("/status")).json()
                assert st_wiki["wiki_cards"] == 1 and http_wiki["wiki_cards"] == 1
                assert st_wiki["raw_docs"] == 1 and http_wiki["raw_docs"] == 1

                opt_status_path.parent.mkdir(parents=True, exist_ok=True)
                opt_status_path.write_text(
                    json.dumps(
                        {
                            "state": "failed",
                            "pid": 4321,
                            "stage": "scout",
                            "best_scout_val_score": 0.42,
                            "best_val_score": None,
                            "trainset_pass1_r5": 0.75,
                            "trainset_pass2_r5": None,
                            "error": f"Auth failed with key={secret_key} Bearer tok_xyz",
                            "extra_ignored": "drop-me",
                        }
                    ),
                    encoding="utf-8",
                )
                st_opt = await _read_json_resource(client, "yaw://status")
                http_opt = (await hc.get("/status")).json()
                for snap in (st_opt, http_opt):
                    assert snap["optimization"] == {
                        "state": "failed",
                        "pid": 4321,
                        "stage": "scout",
                        "best_scout_val_score": 0.42,
                        "trainset_pass1_r5": 0.75,
                        "error": "Auth failed with key=[REDACTED] Bearer [REDACTED]",
                    }
                    assert secret_key not in json.dumps(snap)

                assert cfg.optimization_status_path == opt_status_path
                # Oversized (>64 KiB), malformed JSON, invalid UTF-8, and OSError are safely omitted
                opt_status_path.write_text("x" * 65537, encoding="utf-8")
                assert "optimization" not in await _read_json_resource(client, "yaw://status")
                assert "optimization" not in (await hc.get("/status")).json()

                opt_status_path.write_text("{corrupt", encoding="utf-8")
                st_corrupt = await hc.get("/status")
                assert st_corrupt.status_code == 200
                assert "optimization" not in st_corrupt.json()
                assert "optimization" not in await _read_json_resource(client, "yaw://status")

                opt_status_path.write_bytes(b"\xff\xfe\xfd")
                st_bad_utf8 = await hc.get("/status")
                assert st_bad_utf8.status_code == 200
                assert "optimization" not in st_bad_utf8.json()

                opt_status_path.unlink()
                opt_status_path.mkdir()
                st_dir = await hc.get("/status")
                assert st_dir.status_code == 200
                assert "optimization" not in st_dir.json()
                opt_status_path.rmdir()

    asyncio.run(_verify())
