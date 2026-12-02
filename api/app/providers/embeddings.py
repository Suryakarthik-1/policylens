"""Embedding providers behind one small interface."""

import asyncio
import hashlib
import math
import time
from collections import deque
from typing import Any, Protocol

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings
from app.providers.llm import is_transient


class Embedder(Protocol):
    """Anything that turns texts into fixed-size vectors."""

    model: str
    dim: int

    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        """Embed a batch of texts."""
        ...


def _normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3.5 chars/token) for client-side quota pacing."""
    return max(1, int(len(text) / 3.5) + 1)


class RateLimiter:
    """Sliding-window limiter: at most `per_minute` units in any 60 s window."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._sent: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, units: int) -> None:
        units = min(units, self.per_minute)
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()
                used = sum(n for _, n in self._sent)
                if used + units <= self.per_minute:
                    self._sent.append((now, units))
                    return
                await asyncio.sleep(60 - (now - self._sent[0][0]) + 0.1)


class GeminiEmbedder:
    """Google Gemini embeddings (gemini-embedding-001, truncated to `dim`).

    The free tier counts every text in a batch as one request (100/min), so batches are
    split and paced by a client-side limiter instead of tripping 429s.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        dim: int,
        per_minute: int = 90,
        tokens_per_minute: int = 25000,
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim
        self._requests = RateLimiter(per_minute)
        self._tokens = RateLimiter(tokens_per_minute)

    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        """Send batches that fit both the per-minute text and token budgets."""
        out: list[list[float]] = []
        batch: list[str] = []
        batch_tokens = 0
        for t in [*texts, None]:
            cost = 0 if t is None else estimate_tokens(t)
            full = len(batch) >= self._requests.per_minute or (
                batch_tokens + cost > self._tokens.per_minute
            )
            if batch and (t is None or full):
                await self._requests.acquire(len(batch))
                await self._tokens.acquire(batch_tokens)
                out.extend(await self._embed(batch, is_query))
                batch, batch_tokens = [], 0
            if t is not None:
                batch.append(t)
                batch_tokens += cost
        return out

    @retry(
        wait=wait_exponential(min=2, max=65),  # free-tier quota windows are ~60 s
        stop=stop_after_attempt(8),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    async def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        from google.genai import types

        resp = await self._client.aio.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
                output_dimensionality=self.dim,
            ),
        )
        # Truncated Matryoshka embeddings must be re-normalised for cosine.
        return [_normalise(list(e.values or [])) for e in resp.embeddings or []]


class JinaEmbedder:
    """Jina AI embeddings API (default jina-embeddings-v5-text-small, truncated to `dim`).

    Runs nothing locally. Uses Jina's retrieval task adapters: `retrieval.query` for
    questions, `retrieval.passage` for document chunks.
    """

    URL = "https://api.jina.ai/v1/embeddings"

    def __init__(self, api_key: str, model: str, dim: int, tokens_per_minute: int = 90000) -> None:
        self._key = api_key
        self.model = model
        self.dim = dim
        self._tokens = RateLimiter(tokens_per_minute)

    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        batch: list[str] = []
        batch_tokens = 0
        budget = min(self._tokens.per_minute, 60000)
        for t in [*texts, None]:
            cost = 0 if t is None else estimate_tokens(t)
            if batch and (t is None or batch_tokens + cost > budget or len(batch) >= 128):
                await self._tokens.acquire(batch_tokens)
                out.extend(await self._embed(batch, is_query))
                batch, batch_tokens = [], 0
            if t is not None:
                batch.append(t)
                batch_tokens += cost
        return out

    @retry(
        wait=wait_exponential(min=2, max=65),
        stop=stop_after_attempt(6),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    async def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                self.URL,
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": self.model,
                    "task": "retrieval.query" if is_query else "retrieval.passage",
                    "dimensions": self.dim,
                    "normalized": True,
                    "embedding_type": "float",
                    "truncate": True,
                    "input": texts,
                },
            )
        if r.status_code >= 400:
            raise ApiError(r.status_code, r.text[:300])
        data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
        vecs = [_normalise(list(d["embedding"])[: self.dim]) for d in data]
        if len(vecs) != len(texts) or any(len(v) != self.dim for v in vecs):
            raise ValueError(
                f"Jina returned {len(vecs)} vectors of dim {len(vecs[0]) if vecs else 0}"
            )
        return vecs


class ApiError(Exception):
    """HTTP error from an embedding/rerank API; `code` drives retry decisions."""

    def __init__(self, code: int, body: str) -> None:
        super().__init__(f"{code}: {body}")
        self.code = code


class LocalEmbedder:
    """Local open-source embeddings (default BAAI/bge-base-en-v1.5, 768-d); no API key.

    Uses fastembed (ONNX, no PyTorch: small Docker image) when installed, otherwise
    sentence-transformers. Both run the same model, so vectors are interchangeable.
    """

    # bge v1.5 retrieval convention: instruction prefix on queries only.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str, dim: int) -> None:
        self.model = model
        self.dim = dim
        self._impl: Any = None
        self._backend = ""

    def _load(self) -> Any:
        if self._impl is None:
            try:
                from fastembed import TextEmbedding

                self._impl, self._backend = TextEmbedding(self.model), "fastembed"
            except ImportError:
                from sentence_transformers import SentenceTransformer

                self._impl = SentenceTransformer(self.model, device="cpu")
                self._backend = "st"
        return self._impl

    def _encode(self, texts: list[str]) -> list[list[float]]:
        impl = self._load()
        if self._backend == "fastembed":
            vecs = [list(map(float, v)) for v in impl.embed(texts, batch_size=32)]
        else:
            vecs = impl.encode(texts, batch_size=32, normalize_embeddings=True).tolist()
        return [_normalise(v[: self.dim]) for v in vecs]

    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if is_query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        # CPU-bound: keep it off the event loop.
        return await asyncio.to_thread(self._encode, texts)


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder for tests and offline dev."""

    def __init__(self, dim: int = 768) -> None:
        self.model = "fake"
        self.dim = dim

    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            out.append(_normalise(v))
        return out


def get_embedder(settings: Settings) -> Embedder:
    """Build the embedder chosen by EMBEDDING_PROVIDER."""
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        return GeminiEmbedder(
            settings.gemini_api_key,
            settings.embedding_model,
            settings.embedding_dim,
            settings.embedding_rpm,
            settings.embedding_tpm,
        )
    if settings.embedding_provider == "jina":
        if not settings.jina_api_key:
            raise RuntimeError("JINA_API_KEY is required when EMBEDDING_PROVIDER=jina")
        return JinaEmbedder(settings.jina_api_key, settings.embedding_model, settings.embedding_dim)
    if settings.embedding_provider == "local":
        return LocalEmbedder(settings.embedding_model, settings.embedding_dim)
    if settings.embedding_provider == "fake":
        return FakeEmbedder(settings.embedding_dim)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
