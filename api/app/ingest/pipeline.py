"""Background ingestion job: runs the full pipeline and records progress."""

import logging
import uuid
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.ingest.chunk import chunk_pages
from app.ingest.clean import clean_pages
from app.ingest.embed import embed_with_cache
from app.ingest.parse import extract_pages
from app.models import Chunk, DocStatus, Document
from app.providers.embeddings import Embedder

log = logging.getLogger(__name__)


async def _set(session: AsyncSession, doc: Document, **fields: object) -> None:
    for k, v in fields.items():
        setattr(doc, k, v)
    await session.commit()


async def ingest_document(
    doc_id: uuid.UUID,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    settings: Settings,
) -> None:
    """Parse, clean, chunk, embed and store one document. Never raises."""
    async with sessionmaker() as session:
        doc = await session.get(Document, doc_id)
        if doc is None:
            return
        try:
            await _set(session, doc, status=DocStatus.processing, progress=5, error=None)
            data = Path(doc.storage_path).read_bytes()
            pages = clean_pages(extract_pages(data))
            ocr = [str(p.number) for p in pages if p.ocr]
            await _set(
                session, doc, num_pages=len(pages), ocr_pages=",".join(ocr) or None, progress=20
            )

            chunks = chunk_pages(pages, settings.chunk_tokens, settings.chunk_overlap_tokens)
            if not chunks:
                raise ValueError("No extractable text found in this PDF")
            await _set(session, doc, progress=35)

            vectors = await embed_with_cache(
                session, embedder, [c.text for c in chunks], settings.embedding_batch_size
            )
            await session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
            session.add_all(
                Chunk(
                    document_id=doc.id,
                    chunk_index=c.index,
                    text=c.text,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    section=c.section,
                    embedding=v,
                )
                for c, v in zip(chunks, vectors, strict=True)
            )
            await _set(session, doc, status=DocStatus.ready, progress=100)
            log.info("ingested %s: %d pages, %d chunks", doc.filename, len(pages), len(chunks))
        except Exception as exc:
            log.exception("ingestion failed for %s", doc_id)
            await session.rollback()
            await _set(session, doc, status=DocStatus.failed, error=str(exc)[:1000])
