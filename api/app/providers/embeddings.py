"""Embedding providers behind one small interface."""

import hashlib
import math
from typing import Protocol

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


class GeminiEmbedder:
    """Google Gemini embeddings (gemini-embedding-001, truncated to `dim`)."""

    def __init__(self, api_key: str, model: str, dim: int) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim

    @retry(
        wait=wait_exponential(min=1, max=30),
        stop=stop_after_attempt(5),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    async def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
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
            settings.gemini_api_key, settings.embedding_model, settings.embedding_dim
        )
    if settings.embedding_provider == "fake":
        return FakeEmbedder(settings.embedding_dim)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
