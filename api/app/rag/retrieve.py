"""Vector retrieval over a user's ready documents."""

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Chunk, DocStatus, Document


@dataclass
class Retrieved:
    """A retrieved chunk with its similarity score (cosine, higher is better)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    storage_path: str
    text: str
    page_start: int
    page_end: int
    section: str | None
    score: float


async def vector_search(
    session: AsyncSession,
    user_id: str,
    query_vec: list[float],
    k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[Retrieved]:
    """Top-k chunks by cosine similarity, scoped to the user's (selected) documents."""
    distance = Chunk.embedding.cosine_distance(query_vec).label("distance")
    stmt = (
        select(Chunk, Document.filename, Document.storage_path, distance)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.user_id == user_id, Document.status == DocStatus.ready)
        .order_by(distance)
        .limit(k)
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))
    rows = await session.execute(stmt)
    return [
        Retrieved(
            chunk_id=c.id,
            document_id=c.document_id,
            filename=fn,
            storage_path=sp,
            text=c.text,
            page_start=c.page_start,
            page_end=c.page_end,
            section=c.section,
            score=1.0 - float(d),
        )
        for c, fn, sp, d in rows.all()
    ]
