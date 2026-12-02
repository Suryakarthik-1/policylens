"""Batched embedding with a Postgres-backed cache keyed by text hash."""

import hashlib

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import EmbeddingCache
from app.providers.embeddings import Embedder


def cache_key(model: str, text: str, is_query: bool = False) -> str:
    """Stable cache key for (model, task type, text); query and document embeddings differ."""
    kind = "q" if is_query else "d"
    return hashlib.sha256(f"{model}\x00{kind}\x00{text}".encode()).hexdigest()


async def embed_with_cache(
    session: AsyncSession,
    embedder: Embedder,
    texts: list[str],
    batch_size: int = 64,
    *,
    is_query: bool = False,
) -> list[list[float]]:
    """Return embeddings for `texts`, calling the provider only for cache misses."""
    keys = [cache_key(embedder.model, t, is_query) for t in texts]
    rows = await session.execute(
        select(EmbeddingCache.key, EmbeddingCache.embedding).where(EmbeddingCache.key.in_(keys))
    )
    found: dict[str, list[float]] = {k: list(v) for k, v in rows.all()}

    missing = [i for i, k in enumerate(keys) if k not in found]
    for start in range(0, len(missing), batch_size):
        idx = missing[start : start + batch_size]
        vectors = await embedder.embed([texts[i] for i in idx], is_query=is_query)
        new = {keys[i]: v for i, v in zip(idx, vectors, strict=True)}
        found.update(new)
        await session.execute(
            insert(EmbeddingCache)
            .values([{"key": k, "embedding": v} for k, v in new.items()])
            .on_conflict_do_nothing()
        )
    return [found[k] for k in keys]
