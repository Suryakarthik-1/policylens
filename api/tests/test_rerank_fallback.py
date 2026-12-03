"""A failing re-ranker degrades to the hybrid ranking instead of failing the question."""

import uuid
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.rag import search
from app.rag.retrieve import Retrieved


class DownReranker:
    name = "down"

    async def score(self, query: str, passages: list[str]) -> list[float]:
        req = httpx.Request("POST", "https://rerank.test")
        raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))


async def test_rate_limited_reranker_falls_back_to_hybrid(monkeypatch: pytest.MonkeyPatch) -> None:
    fields: dict[str, Any] = {
        "chunk_id": uuid.uuid4(),
        "document_id": uuid.uuid4(),
        "filename": "p.pdf",
        "storage_path": "p.pdf",
        "text": "cover",
        "page_start": 1,
        "page_end": 1,
        "section": None,
        "score": 0.8,
        "vector_score": 0.8,
    }
    chunk = Retrieved(**fields)
    monkeypatch.setattr(search, "embed_with_cache", AsyncMock(return_value=[[0.0]]))
    monkeypatch.setattr(search, "vector_search", AsyncMock(return_value=[chunk]))
    monkeypatch.setattr(search, "text_search", AsyncMock(return_value=[]))
    got = await search.retrieve(
        session=AsyncMock(),
        embedder=AsyncMock(),
        reranker=DownReranker(),
        settings=Settings(),
        user_id="u",
        query="q",
        mode="hybrid_rerank",
    )
    assert [c.chunk_id for c in got] == [chunk.chunk_id]
    assert got[0].rerank_score is None
