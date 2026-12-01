"""Retrieval: pgvector cosine, Postgres full-text, Reciprocal Rank Fusion, re-ranking."""

import uuid
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import Select, Text, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Chunk, DocStatus, Document


@dataclass
class Retrieved:
    """A retrieved chunk. `score` is the final ranking score for the active mode."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    storage_path: str
    text: str
    page_start: int
    page_end: int
    section: str | None
    score: float
    vector_score: float | None = None  # cosine similarity
    text_score: float | None = None  # ts_rank_cd
    rrf_score: float | None = None
    rerank_score: float | None = None


def _base(user_id: str, document_ids: list[uuid.UUID] | None, *cols: Any) -> Select[Any]:
    stmt = (
        select(Chunk, Document.filename, Document.storage_path, *cols)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.user_id == user_id, Document.status == DocStatus.ready)
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))
    return stmt


def _row(c: Chunk, fn: str, sp: str, **scores: float) -> Retrieved:
    main = next(iter(scores.values()))
    return Retrieved(
        c.id, c.document_id, fn, sp, c.text, c.page_start, c.page_end, c.section, main, **scores
    )


async def vector_search(
    session: AsyncSession,
    user_id: str,
    query_vec: list[float],
    k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[Retrieved]:
    """Top-k chunks by cosine similarity, scoped to the user's (selected) documents."""
    distance = Chunk.embedding.cosine_distance(query_vec).label("distance")
    stmt = _base(user_id, document_ids, distance).order_by(distance).limit(k)
    rows = await session.execute(stmt)
    return [_row(c, fn, sp, vector_score=1.0 - float(d)) for c, fn, sp, d in rows.all()]


async def text_search(
    session: AsyncSession,
    user_id: str,
    query: str,
    k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[Retrieved]:
    """Top-k chunks by Postgres full-text rank (BM25-style ts_rank_cd).

    The query's terms are OR-ed: natural-language questions rarely have every word in
    one chunk, and ranking rewards chunks matching more (and rarer, denser) terms.
    """
    or_query = func.replace(cast(func.plainto_tsquery("english", query), Text), "&", "|")
    tsq = func.to_tsquery("english", or_query)
    rank = func.ts_rank_cd(Chunk.tsv, tsq, 32).label("rank")  # 32: rank/(rank+1), in [0,1)
    stmt = _base(user_id, document_ids, rank).where(Chunk.tsv.op("@@")(tsq))
    rows = await session.execute(stmt.order_by(rank.desc()).limit(k))
    return [_row(c, fn, sp, text_score=float(r)) for c, fn, sp, r in rows.all()]


def rrf_fuse(rankings: list[list[Retrieved]], k: int = 60) -> list[Retrieved]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)).

    Rank-based, so it needs no score calibration between cosine and ts_rank.
    Keeps every per-retriever score seen for a chunk.
    """
    fused: dict[uuid.UUID, Retrieved] = {}
    totals: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for rank, r in enumerate(ranking, 1):
            totals[r.chunk_id] = totals.get(r.chunk_id, 0.0) + 1.0 / (k + rank)
            prev = fused.get(r.chunk_id)
            fused[r.chunk_id] = (
                r
                if prev is None
                else replace(
                    prev,
                    vector_score=prev.vector_score
                    if prev.vector_score is not None
                    else r.vector_score,
                    text_score=prev.text_score if prev.text_score is not None else r.text_score,
                )
            )
    out = [replace(r, rrf_score=totals[cid], score=totals[cid]) for cid, r in fused.items()]
    return sorted(out, key=lambda r: r.score, reverse=True)
