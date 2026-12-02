"""Re-rankers: score (query, passage) pairs jointly. Higher is more relevant."""

import asyncio
import importlib.util
import logging
import math
from typing import Any, Protocol

import httpx

from app.config import Settings

log = logging.getLogger(__name__)


class Reranker(Protocol):
    """Returns one relevance score in [0, 1] per passage."""

    name: str

    async def score(self, query: str, passages: list[str]) -> list[float]:
        """Score passages against the query."""
        ...


def to_probabilities(raw: list[float]) -> list[float]:
    """Map scores to [0, 1]. Newer sentence-transformers already apply a sigmoid for
    single-label cross-encoders; older ones return logits. Applying it twice squashes
    every score into [0.5, 0.73], so only apply it when the values are clearly logits."""
    if all(0.0 <= x <= 1.0 for x in raw):
        return raw
    return [1.0 / (1.0 + math.exp(-x)) for x in raw]


class CrossEncoderReranker:
    """Local cross-encoder (default BAAI/bge-reranker-base) via sentence-transformers."""

    def __init__(self, model: str) -> None:
        self.name = model
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name, max_length=512)
        return self._model

    def _predict(self, query: str, passages: list[str]) -> list[float]:
        raw = [
            float(x) for x in self._load().predict([(query, p) for p in passages], batch_size=16)
        ]
        return to_probabilities(raw)

    async def score(self, query: str, passages: list[str]) -> list[float]:
        # CPU-bound: keep it off the event loop.
        return await asyncio.to_thread(self._predict, query, passages)


class CohereReranker:
    """Cohere Rerank API: no local model, good for small free-tier hosts."""

    def __init__(self, api_key: str, model: str) -> None:
        self.name = f"cohere:{model}"
        self._key = api_key
        self._model = model

    async def score(self, query: str, passages: list[str]) -> list[float]:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                "https://api.cohere.com/v2/rerank",
                headers={"Authorization": f"Bearer {self._key}"},
                json={"model": self._model, "query": query, "documents": passages},
            )
            r.raise_for_status()
        scores = [0.0] * len(passages)
        for item in r.json()["results"]:
            scores[item["index"]] = float(item["relevance_score"])
        return scores


class JinaReranker:
    """Jina AI Rerank API (default jina-reranker-v3.5): nothing runs locally."""

    URL = "https://api.jina.ai/v1/rerank"

    def __init__(self, api_key: str, model: str) -> None:
        self.name = f"jina:{model}"
        self._key = api_key
        self._model = model

    async def score(self, query: str, passages: list[str]) -> list[float]:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                self.URL,
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": self._model,
                    "query": query,
                    "documents": passages,
                    "top_n": len(passages),
                    "return_documents": False,
                },
            )
            r.raise_for_status()
        scores = [0.0] * len(passages)
        for item in r.json()["results"]:
            scores[item["index"]] = float(item["relevance_score"])
        return to_probabilities(scores)


class FakeReranker:
    """Word-overlap scorer for tests."""

    name = "fake"

    async def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [len(q & set(p.lower().split())) / (len(q) or 1) for p in passages]


def get_reranker(settings: Settings) -> Reranker | None:
    """Build the re-ranker chosen by RERANKER (None disables re-ranking)."""
    match settings.reranker:
        case "none" | "":
            return None
        case "cross_encoder":
            if importlib.util.find_spec("sentence_transformers") is None:
                log.warning(
                    "RERANKER=cross_encoder but sentence-transformers is not installed "
                    "(pip install '.[rerank]'); falling back to hybrid without re-ranking"
                )
                return None
            return CrossEncoderReranker(settings.reranker_model)
        case "cohere":
            if not settings.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is required when RERANKER=cohere")
            return CohereReranker(settings.cohere_api_key, settings.cohere_rerank_model)
        case "jina":
            if not settings.jina_api_key:
                raise RuntimeError("JINA_API_KEY is required when RERANKER=jina")
            return JinaReranker(settings.jina_api_key, settings.jina_rerank_model)
        case "fake":
            return FakeReranker()
    raise ValueError(f"Unknown RERANKER: {settings.reranker}")
