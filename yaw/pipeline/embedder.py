"""Pooled OpenAI HTTP batch embedder and CocoIndex batching adapter."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable
from typing import Any, Literal

import cocoindex as coco
import numpy as np
import openai
from numpy.typing import NDArray

from yaw.core import YawConfig, YawRuntimeError
from yaw.retrieval import normalize_embedding_batch


def _is_base64_rejection(exc: openai.APIStatusError) -> bool:
    if exc.status_code not in (400, 422):
        return False
    detail = str(exc).lower()
    return "encoding_format" in detail or "base64" in detail


class OpenAIBatchEmbedder:
    """Pooled sync/async OpenAI HTTP embeddings client with batching and base64 decoding."""

    def __init__(self, cfg: YawConfig) -> None:
        self._base_url = cfg.base_url
        self._api_key = cfg.api_key or "yaw"
        self._batch_size = max(1, int(cfg.embed_batch_size))
        self._embed_model = cfg.embedding_model.split("/", 1)[-1]
        self._slot_cap = max(1, int(cfg.embed_max_in_flight))
        self._slot_in_flight = 0
        self._slot_cond = threading.Condition()
        self._async_waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[Any]]] = deque()
        self._pending_grants: set[asyncio.Future[Any]] = set()
        self._encoding_format: Literal["base64", "float"] = "base64"
        self._sync_lock = threading.Lock()
        self._sync_client: openai.OpenAI | None = None
        self._async_client: openai.AsyncOpenAI | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None

    def _prune_async_waiters_locked(self) -> None:
        if self._async_waiters:
            self._async_waiters = deque(
                (w_loop, w_fut) for w_loop, w_fut in self._async_waiters if not w_loop.is_closed() and not w_fut.done()
            )

    def _grant_async_waiter(self, fut: asyncio.Future[Any]) -> None:
        with self._slot_cond:
            if fut not in self._pending_grants:
                return
            self._pending_grants.remove(fut)
            if fut.done():
                self._release_slot_locked()
                return
            fut.set_result(None)

    def _release_slot_locked(self) -> None:
        self._slot_in_flight -= 1
        while self._async_waiters:
            w_loop, w_fut = self._async_waiters.popleft()
            if w_loop.is_closed() or w_fut.done():
                continue
            self._slot_in_flight += 1
            self._pending_grants.add(w_fut)
            try:
                w_loop.call_soon_threadsafe(self._grant_async_waiter, w_fut)
            except RuntimeError:
                self._pending_grants.discard(w_fut)
                self._slot_in_flight -= 1
                continue
            return
        self._slot_cond.notify()

    def _release_slot(self) -> None:
        with self._slot_cond:
            self._release_slot_locked()

    @contextlib.contextmanager
    def _sync_slot(self) -> Any:
        with self._slot_cond:
            while self._slot_in_flight >= self._slot_cap:
                self._slot_cond.wait()
            self._slot_in_flight += 1
        try:
            yield
        finally:
            self._release_slot()

    @contextlib.asynccontextmanager
    async def _async_slot(self) -> AsyncGenerator[None]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] | None = None
        with self._slot_cond:
            self._prune_async_waiters_locked()
            if self._slot_in_flight < self._slot_cap and not self._async_waiters:
                self._slot_in_flight += 1
            else:
                fut = loop.create_future()
                self._async_waiters.append((loop, fut))
        if fut is not None:
            try:
                await fut
            except BaseException:
                with self._slot_cond:
                    entry = (loop, fut)
                    if entry in self._async_waiters:
                        self._async_waiters.remove(entry)
                    elif fut in self._pending_grants:
                        self._pending_grants.remove(fut)
                        self._release_slot_locked()
                    elif fut.done() and not fut.cancelled():
                        self._release_slot_locked()
                raise
        try:
            yield
        finally:
            self._release_slot()

    def _get_sync_client(self) -> openai.OpenAI:
        with self._sync_lock:
            if self._sync_client is None:
                self._sync_client = openai.OpenAI(
                    api_key=self._api_key,
                    base_url=self._base_url,
                    max_retries=0,
                )
            return self._sync_client

    def _get_async_client(self) -> openai.AsyncOpenAI:
        loop = asyncio.get_running_loop()
        if self._async_client is None or self._async_loop is not loop or self._async_loop.is_closed():
            self._async_client = openai.AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                max_retries=0,
            )
            self._async_loop = loop
        return self._async_client

    @staticmethod
    def _decode_embeddings_response(resp: Any, expected_count: int) -> list[Any]:
        data = resp["data"] if isinstance(resp, dict) else resp.data
        if len(data) != expected_count:
            raise YawRuntimeError(
                "MODEL_ERROR",
                f"Expected {expected_count} embedding vectors, got {len(data)}.",
            )
        if len(data) > 1:
            data = sorted(data, key=lambda d: d["index"] if isinstance(d, dict) else d.index)
        out: list[Any] = []
        for item in data:
            emb = item["embedding"] if isinstance(item, dict) else item.embedding
            out.append(np.frombuffer(base64.b64decode(emb), dtype="<f4") if isinstance(emb, str) else emb)
        return out

    def _should_retry_float(self, fmt: Literal["base64", "float"], exc: openai.APIStatusError) -> bool:
        if fmt == "base64" and _is_base64_rejection(exc):
            self._encoding_format = "float"
            return True
        return False

    def _split_batches(self, texts: list[str]) -> list[list[str]]:
        return [texts[start : start + self._batch_size] for start in range(0, len(texts), self._batch_size)]

    def _sync_batch(self, client: openai.OpenAI, batch: list[str]) -> list[Any]:
        for fmt in (self._encoding_format, "float"):
            try:
                with self._sync_slot():
                    raw = client.embeddings.with_raw_response.create(
                        model=self._embed_model, input=batch, encoding_format=fmt
                    )
                return self._decode_embeddings_response(json.loads(raw.content), len(batch))
            except openai.APIStatusError as exc:
                if not self._should_retry_float(fmt, exc):
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def _async_batch(self, client: openai.AsyncOpenAI, batch: list[str]) -> list[Any]:
        for fmt in (self._encoding_format, "float"):
            try:
                async with self._async_slot():
                    raw = await client.embeddings.with_raw_response.create(
                        model=self._embed_model, input=batch, encoding_format=fmt
                    )
                return self._decode_embeddings_response(json.loads(raw.content), len(batch))
            except openai.APIStatusError as exc:
                if not self._should_retry_float(fmt, exc):
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    def __call__(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        client = self._get_sync_client()
        vectors = [vec for batch in self._split_batches(texts) for vec in self._sync_batch(client, batch)]
        return normalize_embedding_batch(vectors, label="Embedder")

    async def acall(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed texts asynchronously via pooled AsyncOpenAI."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        client = self._get_async_client()
        batches = self._split_batches(texts)
        if len(batches) == 1:
            return normalize_embedding_batch(await self._async_batch(client, batches[0]), label="Embedder")
        results = await asyncio.gather(*(self._async_batch(client, batch) for batch in batches))
        vectors = [vec for part in results for vec in part]
        return normalize_embedding_batch(vectors, label="Embedder")

    async def aclose(self) -> None:
        """Close the pooled OpenAI HTTP clients if open."""
        with self._sync_lock:
            sync_client = self._sync_client
            self._sync_client = None
        if sync_client is not None:
            sync_client.close()
        client = self._async_client
        bound_loop = self._async_loop
        self._async_client = None
        self._async_loop = None
        if client is None:
            return
        running_loop = asyncio.get_running_loop()
        if bound_loop is None or (bound_loop is running_loop and not bound_loop.is_closed()):
            await client.close()


class PipelineEmbedder:
    """CocoIndex-native batching adapter over a batch embed callable."""

    def __init__(
        self,
        embed_fn: Callable[[list[str]], NDArray[np.float32]],
        *,
        memo_key: object = None,
        batch_size: int,
        max_in_flight: int,
    ) -> None:
        self._embed_fn = embed_fn
        self._memo_key = memo_key
        self._dim: int | None = None
        self._dim_lock = threading.Lock()
        self.embed = coco.fn.as_async(
            batching=True,
            max_batch_size=max(1, batch_size),
            max_in_flight=max(1, max_in_flight),
        )(self._embed_batch)

    async def invoke(self, texts: list[str]) -> NDArray[np.float32]:
        if isinstance(self._embed_fn, OpenAIBatchEmbedder):
            return await self._embed_fn.acall(texts)
        raw = await asyncio.to_thread(self._embed_fn, texts)
        return np.asarray(raw, dtype=np.float32)

    async def aclose(self) -> None:
        """Close the underlying OpenAIBatchEmbedder client on the active event loop if present."""
        if isinstance(self._embed_fn, OpenAIBatchEmbedder):
            await self._embed_fn.aclose()

    def __coco_memo_key__(self) -> object:
        return self._memo_key

    async def _embed_batch(self, texts: list[str]) -> list[NDArray[np.float32]]:
        if not texts:
            return []
        arr = np.asarray(await self.invoke(texts), dtype=np.float32)
        if arr.ndim == 1 and len(texts) == 1:
            arr = arr.reshape(1, -1)
        if (arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] < 1) and len(texts) > 1:
            raise coco.RetryWithSmallerBatch()
        expected_dim = self._dim
        if isinstance(self._embed_fn, OpenAIBatchEmbedder):
            if (
                arr.ndim != 2
                or arr.shape[0] != len(texts)
                or arr.shape[1] < 1
                or (expected_dim is not None and arr.shape[1] != expected_dim)
            ):
                raise YawRuntimeError("MODEL_ERROR", f"Embedder produced invalid embedding array shape {arr.shape}.")
            unit = arr
        else:
            unit = normalize_embedding_batch(
                arr,
                expected_rows=len(texts),
                expected_dim=expected_dim,
                label="Embedder",
            )
        if expected_dim is None:
            with self._dim_lock:
                if self._dim is None:
                    self._dim = int(unit.shape[1])
        return list(unit)


EMBEDDER = coco.ContextKey[PipelineEmbedder]("yaw/pipeline/embedder", detect_change=True)
