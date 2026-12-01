"""Unmocked integration tests for declarative CocoIndex 5-table SQLite, unicode61 FTS5, and SoA RaBitQ pipeline."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, override

import cocoindex as coco
import numpy as np
import openai
import pytest
from numpy.typing import NDArray

from tests.pipeline.pipeline_helpers import (
    _hash_embed,
    _keepalive_embed_server,
    _loopback_embed_server_handler,
    _make_http_cfg,
    _open_ro,
    _wire_server,
)
from tests.wire_replay import (
    make_test_config,
    render_embeddings_response,
    topic_embed_vec,
)
from yaw.core import (
    YawRuntimeError,
    format_query_for_embedding,
)
from yaw.pipeline import (
    OpenAIBatchEmbedder,
    PipelineEmbedder,
    chunk_file_content,
    close_pipeline,
    drop_pipeline,
    list_user_tables,
    start_pipeline,
    update_pipeline_once,
)
from yaw.retrieval import normalize_embedding_batch


def test_loopback_dspy_embedder_pipeline(tmp_path: Path) -> None:
    with _wire_server(embed_dim=10, embed_vec_fn=lambda t: topic_embed_vec(t, dim=10) * 3.0) as (_srv, state):
        cfg = make_test_config(
            tmp_path,
            base_url=state["base_url"],
            api_key="test-token",
            provider="openai",
            embedding_model="embeddinggemma-2",
            embedding_task_mode="distinct-titled",
        )
        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "note.md").write_text("# Photonic Core\nOptical waveguide routing.\n", encoding="utf-8")

        embed_fn = OpenAIBatchEmbedder(cfg)
        session = start_pipeline(cfg, embed_fn=embed_fn, live=False)
        try:
            update_pipeline_once(session)
            assert any(s.startswith("title: Photonic Core | text: # Photonic Core\n") for s in state["embed_inputs"])
            assert state["embeddings"] >= 1
            with _open_ro(cfg.db_path) as conn:
                blob = conn.execute("SELECT embedding_f16 FROM chunks").fetchone()[0]
                vec = np.frombuffer(blob, dtype="<f2").astype(np.float32)
                assert abs(float(np.linalg.norm(vec)) - 1.0) < 5e-3
        finally:
            close_pipeline(session)


def test_dspy_batch_embedder_acall_batches_errors_and_drop_pipeline(tmp_path: Path) -> None:
    with _wire_server(embed_dim=8, embed_vec_fn=lambda t: topic_embed_vec(t, dim=8) * 2.0) as (_srv, state):
        cfg = make_test_config(
            tmp_path / "acall_ok",
            base_url=state["base_url"],
            api_key="test-token",
            provider="openai",
            embedding_model="acall-model",
            embedding_task_mode="distinct-titled",
            min_chunk_size=10,
            embed_batch_size=2,
        )
        embedder = OpenAIBatchEmbedder(cfg)

        async def _check_acall() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            empty = await embedder.acall([])
            assert empty.shape == (0, 0)
            v1 = await embedder.acall(["one", "two", "b64-three"])
            v2 = await embedder.acall(["four"])
            await embedder.aclose()
            return v1, v2

        v1, v2 = asyncio.run(_check_acall())
        assert v1.shape == (3, 8)
        assert v2.shape == (1, 8)
        assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)
        assert np.allclose(v1, _hash_embed(["one", "two", "b64-three"], dim=8), atol=1e-5)
        assert np.allclose(v2, embedder(["four"]), atol=1e-5)
        sent_batches = [
            req[2]["input"] for req in state["requests"] if req[0].endswith("/embeddings") and req[2] is not None
        ]
        assert sorted(sent_batches[:2]) == sorted([["one", "two"], ["b64-three"]])
        assert sent_batches[2:] == [["four"], ["four"]]
        assert all(
            req[2]["encoding_format"] == "base64"
            for req in state["requests"]
            if req[0].endswith("/embeddings") and req[2] is not None
        )

        # Exercise base64 wire shape via wire_replay + OpenAIBatchEmbedder._decode_embeddings_response
        client = openai.OpenAI(base_url=state["base_url"], api_key="test-token")
        try:
            b64_resp = client.embeddings.create(model="acall-model", input=["alpha", "beta"], encoding_format="base64")
        finally:
            client.close()
        decoded = OpenAIBatchEmbedder._decode_embeddings_response(b64_resp, 2)
        assert np.allclose(normalize_embedding_batch(decoded), _hash_embed(["alpha", "beta"], dim=8), atol=1e-5)
        rendered_b64 = render_embeddings_response(["alpha"], dim=8, encoding_format="base64")
        assert isinstance(rendered_b64["data"][0]["embedding"], str)

        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "note.md").write_text("# Note\nDrop pipeline check.\n", encoding="utf-8")
        sess = start_pipeline(cfg, embed_fn=embedder, live=False)
        try:
            update_pipeline_once(sess)
            with _open_ro(cfg.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
            drop_pipeline(sess)
            with _open_ro(cfg.db_path) as conn:
                remaining = set(list_user_tables(conn))
                assert "chunks" not in remaining and "chunk_fts" not in remaining
        finally:
            close_pipeline(sess)

    # HTTP 500 fails fast (max_retries=0 -> 1 attempt) and symmetrically across __call__ and acall
    err_attempts = 0

    class _ErrHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            nonlocal err_attempts
            err_attempts += 1
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = json.dumps({"error": {"message": "upstream fail"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _loopback_embed_server_handler(_ErrHandler) as err_port:
        err_cfg = make_test_config(
            tmp_path / "acall_err",
            base_url=f"http://127.0.0.1:{err_port}/v1",
            api_key="test-token",
            provider="openai",
            embedding_model="err-model",
            embedding_task_mode="distinct-titled",
            min_chunk_size=10,
        )
        err_emb = OpenAIBatchEmbedder(err_cfg)

        with pytest.raises(Exception) as sync_exc:
            err_emb(["boom"])
        assert type(sync_exc.value).__name__ == "InternalServerError"
        assert err_attempts == 1

        async def _check_err() -> None:
            with pytest.raises(Exception) as async_exc:
                await err_emb.acall(["boom"])
            assert type(async_exc.value).__name__ == "InternalServerError"
            await err_emb.aclose()

        asyncio.run(_check_err())
        assert err_attempts == 2


@pytest.mark.parametrize("asynchronous", [False, True])
def test_embedding_requests_obey_configured_batch_size(tmp_path: Path, asynchronous: bool) -> None:
    # Same shape as optimizer query pre-embedding: distinct inputs, not document chunks.
    texts = [format_query_for_embedding(f"Question {i}: " + "routing " * 35) for i in range(16)]
    with _wire_server(embed_dim=8) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="budget-model"),
            chunk_size=1000,
            embed_batch_size=3,
        )
        embed = OpenAIBatchEmbedder(cfg)
        vectors = asyncio.run(asyncio.to_thread(embed, texts)) if asynchronous else embed(texts)

    requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
    assert [text for batch in requests for text in batch] == texts
    assert all(len(batch) <= cfg.embed_batch_size for batch in requests)
    assert np.allclose(vectors, _hash_embed(texts, dim=8))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_batching_preserves_long_queries_and_ignores_chunk_size(tmp_path: Path, asynchronous: bool) -> None:
    texts = ["a" * 350, "b" * 350, format_query_for_embedding("long query " * 500), "tail"]
    with _wire_server(embed_dim=8) as (_srv, state):
        base = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="budget-model"),
            embed_batch_size=2,
        )
        for chunk_size in (100, 5000):
            state["requests"].clear()
            embed = OpenAIBatchEmbedder(replace(base, chunk_size=chunk_size))
            vectors = asyncio.run(asyncio.to_thread(embed, texts)) if asynchronous else embed(texts)
            requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
            assert requests == [texts[:2], texts[2:]]
            assert np.allclose(vectors, _hash_embed(texts, dim=8))


@pytest.mark.parametrize("batch_size", [70])
def test_native_pipeline_batch_size_is_configured(tmp_path: Path, batch_size: int) -> None:
    with _wire_server(embed_dim=8) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="batch-model"),
            chunk_size=1000,
            embed_batch_size=batch_size,
        )
        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "long.txt").write_text("\n\n".join(f"Paragraph {i}: " + "routing " * 90 for i in range(80)))
        pieces = chunk_file_content(
            "long.txt",
            (cfg.corpus_root / "long.txt").read_text(),
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_size=cfg.min_chunk_size,
        )
        session = start_pipeline(cfg, embed_fn=OpenAIBatchEmbedder(cfg), live=False)
        try:
            update_pipeline_once(session)
            with _open_ro(cfg.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(pieces)
        finally:
            close_pipeline(session)
        requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
    assert sum(map(len, requests)) == len(pieces)
    assert max(map(len, requests)) <= batch_size
    assert all(len(text.encode("utf-8")) <= 1100 for batch in requests for text in batch)
    if batch_size > 1:
        assert max(map(len, requests)) > 1
    if batch_size > 64:
        assert max(map(len, requests)) > 64


def test_batch_size_changes_only_http_grouping_not_chunks(tmp_path: Path) -> None:
    payloads: list[Counter[str]] = []
    snapshots: list[list[Any]] = []
    with _wire_server(embed_dim=8) as (_srv, state):
        for batch_size in (1, 16):
            state["requests"].clear()
            cfg = replace(
                _make_http_cfg(
                    tmp_path / str(batch_size), base_url=state["base_url"], embedding_model="grouping-model"
                ),
                chunk_size=1000,
                embed_batch_size=batch_size,
            )
            assert cfg.corpus_root is not None and cfg.db_path is not None
            cfg.corpus_root.mkdir(parents=True)
            for title in ("Interviewer workload", "Proxy timer skew"):
                body = "\n\n".join(
                    f"Section {i}: " + "Distinct evidence with café, 漢字 and 🧠. " * 20 for i in range(10)
                )
                (cfg.corpus_root / f"{title}.md").write_text(f"# {title}\n\n{body}", encoding="utf-8")
            session = start_pipeline(cfg, embed_fn=OpenAIBatchEmbedder(cfg), live=False)
            try:
                update_pipeline_once(session)
                with _open_ro(cfg.db_path) as conn:
                    snapshots.append(conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall())
            finally:
                close_pipeline(session)
            requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
            payloads.append(Counter(text for batch in requests for text in batch))
            assert max(map(len, requests)) <= batch_size
            if batch_size == 16:
                assert max(map(len, requests)) > 1
    # Exact on-wire text (including title/prefix), IDs, spans, features and vectors.
    assert sum(payloads[0].values()) > 16
    assert payloads[0] == payloads[1]
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("max_in_flight", [1, 2])
def test_http_concurrency_is_shared_by_queries_and_ingestion(tmp_path: Path, max_in_flight: int) -> None:
    release = threading.Event()
    with _wire_server(embed_dim=8, embed_gate=release) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="concurrency-model"),
            embed_batch_size=2,
            embed_max_in_flight=max_in_flight,
        )
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        for i in range(8):
            (cfg.corpus_root / f"note{i}.txt").write_text(f"Routing example {i}.\n", encoding="utf-8")
        embed = OpenAIBatchEmbedder(cfg)
        session = start_pipeline(cfg, embed_fn=embed, live=False)
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [pool.submit(update_pipeline_once, session)]
                futures.extend(pool.submit(embed, [format_query_for_embedding(f"Question {i}")]) for i in range(4))
                try:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline and state["in_flight"] < max_in_flight:
                        time.sleep(0.01)
                    assert state["in_flight"] >= max_in_flight
                finally:
                    release.set()
                for future in futures:
                    future.result(timeout=20)
        finally:
            release.set()
            close_pipeline(session)
        assert state["peak"] == max_in_flight

        # Shared cap also holds when async PipelineEmbedder.invoke and concurrent OpenAIBatchEmbedder.acall race
        async def _verify_async_shared_cap() -> None:
            gate = threading.Event()
            with _wire_server(embed_dim=8, embed_gate=gate) as (_asrv, astate):
                acfg = replace(
                    _make_http_cfg(tmp_path / "async_cap", base_url=astate["base_url"], embedding_model="c-async"),
                    embed_batch_size=2,
                    embed_max_in_flight=max_in_flight,
                )
                assert acfg.corpus_root is not None
                acfg.corpus_root.mkdir(parents=True)
                shared = OpenAIBatchEmbedder(acfg)
                pe = PipelineEmbedder(shared, batch_size=2, max_in_flight=max_in_flight * 2)
                try:
                    t_ing = asyncio.create_task(pe.invoke([f"doc {k}" for k in range(6)]))
                    t_q = asyncio.create_task(shared.acall([f"query {k}" for k in range(6)]))
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline and astate["in_flight"] < max_in_flight:
                        await asyncio.sleep(0.01)
                    assert astate["in_flight"] == max_in_flight
                    gate.set()
                    await t_ing
                    await t_q
                finally:
                    gate.set()
                    await pe.aclose()
                assert astate["peak"] == max_in_flight

        asyncio.run(_verify_async_shared_cap())


def test_dspy_batch_embedder_pooled_keepalive_waves_azure_and_aclose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _keepalive_embed_server() as (port, stats):
        cfg = replace(
            _make_http_cfg(tmp_path / "pooled", base_url=f"http://127.0.0.1:{port}/v1", embedding_model="pooled-model"),
            embed_batch_size=2,
        )
        embedder = OpenAIBatchEmbedder(cfg)

        async def _run_pooled() -> None:
            for i in range(10):
                out = await embedder.acall([f"seq-{i}"])
                assert out.shape == (1, 8)
            assert stats["tcp_conns"] == 1
            assert len(stats["requests"]) == 10
            assert all(r["model"] == "pooled-model" for r in stats["requests"])
            assert all(r["encoding_format"] == "base64" for r in stats["requests"])

            # Verify batch_size slicing + reversed index sorting + base64 decode on pooled client
            sliced = await embedder.acall(["s0", "s1-b64", "s2"])
            assert np.allclose(sliced, _hash_embed(["s0", "s1-b64", "s2"], dim=8), atol=1e-5)
            assert sorted(r["texts"] for r in stats["requests"][-2:]) == sorted([["s0", "s1-b64"], ["s2"]])

            await asyncio.gather(*(embedder.acall([f"w1-{i}"]) for i in range(32)))
            threads_after_w1 = {t.name for t in threading.enumerate() if t.name.startswith("asyncio_")}
            await asyncio.gather(*(embedder.acall([f"w2-{i}"]) for i in range(32)))
            threads_after_w2 = {t.name for t in threading.enumerate() if t.name.startswith("asyncio_")}
            assert threads_after_w2 - threads_after_w1 == set()

            assert embedder._async_client is not None
            orig_close = embedder._async_client.close
            closed_calls = 0

            async def _spy_close() -> None:
                nonlocal closed_calls
                closed_calls += 1
                await orig_close()

            monkeypatch.setattr(embedder._async_client, "close", _spy_close)
            await embedder.aclose()
            assert closed_calls == 1
            assert embedder._async_client is None
            assert not hasattr(embedder, "_embedder")

        asyncio.run(_run_pooled())


def test_embedder_edge_and_failure_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _wire_server(embed_dim=4, embed_vec_fn=lambda _t: [0.0, 0.0, 0.0, 0.0]) as (_srv, state):
        cfg = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="zero-model")
        dspy_emb = OpenAIBatchEmbedder(cfg)
        empty_out = dspy_emb([])
        assert empty_out.shape == (0, 0)

        assert np.allclose(normalize_embedding_batch([3.0, 4.0]), [[0.6, 0.8]], atol=1e-6)
        with pytest.raises(YawRuntimeError) as exc_nan:
            normalize_embedding_batch([[np.nan, 1.0]])
        assert exc_nan.value.code == "MODEL_ERROR"

        with pytest.raises(YawRuntimeError) as exc_zero_http:
            dspy_emb(["zero-vector"])
        assert exc_zero_http.value.code == "MODEL_ERROR"

        client = openai.OpenAI(base_url=state["base_url"], api_key="test-token")
        try:
            resp = client.embeddings.create(model="zero-model", input=["one"], encoding_format="base64")
        finally:
            client.close()
        with pytest.raises(YawRuntimeError) as exc_cnt:
            OpenAIBatchEmbedder._decode_embeddings_response(resp, 2)
        assert exc_cnt.value.code == "MODEL_ERROR"

    async def _exercise_pipeline_embedder() -> None:
        pe_empty = PipelineEmbedder(lambda ts: np.zeros((len(ts), 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        assert await pe_empty._embed_batch([]) == []

        pe_1d = PipelineEmbedder(lambda _ts: np.array([3.0, 4.0], dtype=np.float32), batch_size=4, max_in_flight=1)
        res_1d = await pe_1d._embed_batch(["single"])
        assert len(res_1d) == 1 and np.allclose(res_1d[0], [0.6, 0.8], atol=1e-6)

        pe_short = PipelineEmbedder(lambda _ts: np.ones((1, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(coco.RetryWithSmallerBatch):
            await pe_short._embed_batch(["a", "b"])

        pe_two = PipelineEmbedder(lambda _ts: np.ones((2, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(YawRuntimeError) as exc_single:
            await pe_two._embed_batch(["only-one"])
        assert exc_single.value.code == "MODEL_ERROR"

        pe_nan = PipelineEmbedder(
            lambda _ts: np.array([[np.nan, 1.0]], dtype=np.float32), batch_size=4, max_in_flight=1
        )
        with pytest.raises(YawRuntimeError) as exc_pnan:
            await pe_nan._embed_batch(["a"])
        assert exc_pnan.value.code == "MODEL_ERROR"

        pe_zero = PipelineEmbedder(lambda _ts: np.zeros((1, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(YawRuntimeError) as exc_pzero:
            await pe_zero._embed_batch(["a"])
        assert exc_pzero.value.code == "MODEL_ERROR"

        dims = iter([4, 8])
        pe_drift = PipelineEmbedder(
            lambda ts: np.ones((len(ts), next(dims)), dtype=np.float32), batch_size=4, max_in_flight=1
        )
        assert len(await pe_drift._embed_batch(["first"])) == 1
        with pytest.raises(YawRuntimeError) as exc_drift:
            await pe_drift._embed_batch(["second"])
        assert exc_drift.value.code == "MODEL_ERROR"

    asyncio.run(_exercise_pipeline_embedder())

    with _wire_server(embed_dim=4) as (_srv, state):
        cfg = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="async-model")

        async def _verify_direct_acall() -> None:
            embedder = OpenAIBatchEmbedder(cfg)

            def _boom_sync(_texts: list[str]) -> NDArray[np.float32]:
                raise AssertionError("PipelineEmbedder must await OpenAIBatchEmbedder.acall, never sync __call__")

            pe = PipelineEmbedder(embedder, batch_size=2, max_in_flight=1)
            with monkeypatch.context() as mp:
                mp.setattr(embedder, "__call__", _boom_sync)
                try:
                    out = await pe.invoke(["alpha", "beta"])
                    assert len(out) == 2 and all(len(v) == 4 for v in out)
                finally:
                    await pe.aclose()

        asyncio.run(_verify_direct_acall())


def test_embedder_base64_parallel_gather_capability_fallback_and_no_double_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.pipeline.embedder as embedder_mod

    # 1. Multi-batch acall parallelizes via asyncio.gather under _async_slot()
    with _wire_server(embed_dim=8, embed_delay_s=0.05) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path / "gather", base_url=state["base_url"], embedding_model="gather-model"),
            embed_batch_size=2,
            embed_max_in_flight=3,
        )
        emb = OpenAIBatchEmbedder(cfg)

        async def _run_gather() -> NDArray[np.float32]:
            try:
                return await emb.acall([f"item-{i}" for i in range(6)])
            finally:
                await emb.aclose()

        vecs = asyncio.run(_run_gather())
        assert vecs.shape == (6, 8)
        assert np.allclose(vecs, _hash_embed([f"item-{i}" for i in range(6)], dim=8), atol=1e-5)
        assert state["peak"] >= 2 and state["peak"] <= 3

    # 2. Capability fallback: only when endpoint explicitly rejects base64 (400/422 mentioning encoding_format/base64)
    seen_formats: list[str | None] = []
    reject_unrelated_400 = [False]

    class _NoB64Handler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            enc_fmt = payload.get("encoding_format")
            seen_formats.append(enc_fmt)
            if reject_unrelated_400[0]:
                err = json.dumps({"error": {"message": "Invalid model name"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            if enc_fmt == "base64":
                err = json.dumps({"error": {"message": "Unsupported encoding_format: 'base64'"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            raw_in = payload["input"]
            texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
            body = json.dumps(render_embeddings_response(texts, dim=4, encoding_format="float")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _loopback_embed_server_handler(_NoB64Handler) as port:
        fb_cfg = _make_http_cfg(tmp_path / "fb", base_url=f"http://127.0.0.1:{port}/v1", embedding_model="fb-model")
        fb_emb = OpenAIBatchEmbedder(fb_cfg)

        async def _check_fb() -> None:
            v1 = await fb_emb.acall(["alpha"])
            v2 = await fb_emb.acall(["beta"])
            assert np.allclose(v1, _hash_embed(["alpha"], dim=4), atol=1e-5)
            assert np.allclose(v2, _hash_embed(["beta"], dim=4), atol=1e-5)
            await fb_emb.aclose()

        asyncio.run(_check_fb())
        assert seen_formats == ["base64", "float", "float"]
        # Subsequent sync call also remembers float without extra base64 roundtrip
        v3 = fb_emb(["gamma"])
        assert np.allclose(v3, _hash_embed(["gamma"], dim=4), atol=1e-5)
        assert seen_formats == ["base64", "float", "float", "float"]

        # Unrelated 400 fails fast without retrying as float
        seen_formats.clear()
        reject_unrelated_400[0] = True
        fb_emb2 = OpenAIBatchEmbedder(fb_cfg)
        with pytest.raises(openai.BadRequestError):
            fb_emb2(["bad-model"])
        assert seen_formats == ["base64"]

    # 3. PipelineEmbedder._embed_batch does not double-normalize OpenAIBatchEmbedder outputs
    with _wire_server(embed_dim=4) as (_srv, state):
        pe_cfg = _make_http_cfg(tmp_path / "no_dup_norm", base_url=state["base_url"], embedding_model="m")
        dspy_emb = OpenAIBatchEmbedder(pe_cfg)
        pe = PipelineEmbedder(dspy_emb, batch_size=4, max_in_flight=2)
        norm_calls = 0
        orig_norm = embedder_mod.normalize_embedding_batch

        def _counting_norm(*args: Any, **kwargs: Any) -> NDArray[np.float32]:
            nonlocal norm_calls
            norm_calls += 1
            return orig_norm(*args, **kwargs)

        monkeypatch.setattr(embedder_mod, "normalize_embedding_batch", _counting_norm)

        async def _check_no_double_norm() -> None:
            try:
                rows = await pe._embed_batch(["one", "two"])
                assert len(rows) == 2 and rows[0].shape == (4,)
                assert norm_calls == 1
            finally:
                await pe.aclose()

        asyncio.run(_check_no_double_norm())


def test_dspy_batch_embedder_async_slot_cancellation_does_not_leak(tmp_path: Path) -> None:
    gate = threading.Event()
    with _wire_server(embed_dim=4, embed_gate=gate) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path / "cancel_slot", base_url=state["base_url"], embedding_model="cancel-slot"),
            embed_batch_size=1,
            embed_max_in_flight=1,
        )
        emb = OpenAIBatchEmbedder(cfg)

        async def _run() -> None:
            # 1. Occupy the single slot via a gated HTTP call.
            holder = asyncio.create_task(emb.acall(["hold-slot"]))
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and state["in_flight"] < 1:
                await asyncio.sleep(0.01)
            assert state["in_flight"] == 1

            # 2. Queue two async waiters: cancel t1 while waiting, and cancel t2 while granted before resuming.
            t1 = asyncio.create_task(emb.acall(["waiter-1"]))
            t2 = asyncio.create_task(emb.acall(["waiter-2"]))
            await asyncio.sleep(0.02)
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1

            # Release holder -> grants slot to t2 via call_soon_threadsafe; cancel t2 before it runs on the loop.
            gate.set()
            t2.cancel()
            await holder
            with pytest.raises(asyncio.CancelledError):
                await t2

            # 3. Verify slot was completely returned (no leak) for both async and sync callers.
            assert emb._slot_in_flight == 0
            assert not emb._pending_grants
            res_async = await emb.acall(["after-cancel-async"])
            assert res_async.shape == (1, 4)
            await emb.aclose()

        try:
            asyncio.run(_run())
        finally:
            gate.set()
        res_sync = emb(["after-cancel-sync"])
        assert res_sync.shape == (1, 4)
        assert emb._slot_in_flight == 0
