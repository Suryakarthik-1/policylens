"""Jina embeddings + rerank clients against a mocked HTTP transport."""

import json
from typing import Any

import httpx
import pytest

from app.providers import embeddings, rerank


def _mock(monkeypatch: pytest.MonkeyPatch, handler: Any, module: Any) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    real = httpx.AsyncClient

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    monkeypatch.setattr(
        module.httpx if hasattr(module, "httpx") else httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(wrapped), **kw),
    )
    return seen


async def test_jina_embedder_sends_task_and_dims(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        data = [
            {"index": i, "embedding": [3.0, 4.0] + [0.0] * 6} for i in range(len(body["input"]))
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    seen = _mock(monkeypatch, handler, embeddings)
    e = embeddings.JinaEmbedder("k", "jina-embeddings-v5-text-small", dim=8)
    [v] = await e.embed(["what is covered?"], is_query=True)
    docs = await e.embed(["a", "b"])
    assert seen[0]["task"] == "retrieval.query" and seen[0]["dimensions"] == 8
    assert seen[1]["task"] == "retrieval.passage"
    assert v[:2] == [0.6, 0.8] and len(docs) == 2


async def test_jina_embedder_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(
        monkeypatch,
        lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}),
        embeddings,
    )
    with pytest.raises(ValueError):
        await embeddings.JinaEmbedder("k", "m", dim=8).embed(["x"])


async def test_jina_embedder_client_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _mock(
        monkeypatch, lambda r: httpx.Response(401, json={"detail": "bad key"}), embeddings
    )
    with pytest.raises(embeddings.ApiError):
        await embeddings.JinaEmbedder("k", "m", dim=8).embed(["x"])
    assert len(calls) == 1


async def test_jina_reranker_maps_scores_by_index(monkeypatch: pytest.MonkeyPatch) -> None:
    results = {
        "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
    }
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json=results), rerank)
    scores = await rerank.JinaReranker("k", "jina-reranker-v3.5").score("q", ["a", "b"])
    assert scores == [0.1, 0.9]
    assert seen[0]["top_n"] == 2 and seen[0]["documents"] == ["a", "b"]
