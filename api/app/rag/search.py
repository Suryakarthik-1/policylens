"""Retrieval orchestration for the three modes we evaluate."""

import logging
import uuid
from dataclasses import replace

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.ingest.embed import embed_with_cache
from app.providers.embeddings import Embedder
from app.providers.rerank import Reranker
from app.rag.retrieve import Retrieved, rrf_fuse, text_search, vector_search

log = logging.getLogger(__name__)


async def retrieve(
    *,
    session: AsyncSession,
    embedder: Embedder,
    reranker: Reranker | None,
    settings: Settings,
    user_id: str,
    query: str,
    document_ids: list[uuid.UUID] | None = None,
    mode: str | None = None,
) -> list[Retrieved]:
    """Return the top-k chunks for `query` using vector, hybrid or hybrid+rerank."""
    mode = mode or settings.retrieval_mode
    if mode not in ("vector", "hybrid", "hybrid_rerank"):
        raise ValueError(f"Unknown retrieval mode: {mode}")
    [qvec] = await embed_with_cache(session, embedder, [query], is_query=True)
    await session.commit()
    k = settings.top_k

    if mode == "vector":
        vec = await vector_search(session, user_id, qvec, k, document_ids)
        return [replace(r, score=r.vector_score or 0.0) for r in vec]

    vec = await vector_search(session, user_id, qvec, settings.candidate_k, document_ids)
    txt = await text_search(session, user_id, query, settings.candidate_k, document_ids)
    fused = rrf_fuse([vec, txt], settings.rrf_k)
    # Text-only hits never got a cosine score; fill it in so refusal gating stays meaningful.
    vec_by_id = {r.chunk_id: r.vector_score for r in vec}
    fused = [replace(r, vector_score=r.vector_score or vec_by_id.get(r.chunk_id)) for r in fused]

    if mode == "hybrid" or reranker is None:
        return fused[:k]

    pool = fused[: settings.rerank_pool]
    try:
        scores = await reranker.score(query, [r.text for r in pool])
    except httpx.HTTPError as e:  # rate limit or outage: a hybrid ranking beats an error page
        log.warning("re-ranker failed (%s); using the hybrid ranking", e)
        return fused[:k]
    ranked = [replace(r, rerank_score=s, score=s) for r, s in zip(pool, scores, strict=True)]
    return sorted(ranked, key=lambda r: r.score, reverse=True)[:k]


def best_vector_score(chunks: list[Retrieved]) -> float:
    """Highest cosine similarity among the chunks (the refusal gate signal)."""
    return max((r.vector_score or 0.0 for r in chunks), default=0.0)
