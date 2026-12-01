"""Hybrid retrieval against real Postgres (fake embeddings, fake re-ranker)."""

import uuid

import pytest
from sqlalchemy import delete

from app.config import Settings
from app.db import SessionLocal
from app.ingest.embed import embed_with_cache
from app.models import Chunk, DocStatus, Document
from app.providers.embeddings import FakeEmbedder
from app.providers.rerank import FakeReranker
from app.rag.retrieve import text_search
from app.rag.search import retrieve

pytestmark = pytest.mark.usefixtures("db_ready")
USER = "test-hybrid"
TEXTS = [
    "Pre-existing diseases are covered after a waiting period of 48 months.",
    "Maternity benefits require 9 months of continuous coverage.",
    "Ambulance charges are reimbursed up to Rs 2,000 per hospitalisation.",
    "The policy can be renewed for life; there is no exit age.",
]


async def _seed() -> uuid.UUID:
    emb = FakeEmbedder()
    async with SessionLocal() as s:
        doc = Document(
            user_id=USER,
            filename="h.pdf",
            sha256=uuid.uuid4().hex,
            storage_path="/x",
            status=DocStatus.ready,
        )
        s.add(doc)
        await s.flush()
        vecs = await embed_with_cache(s, emb, TEXTS)
        s.add_all(
            Chunk(
                document_id=doc.id,
                chunk_index=i,
                text=t,
                page_start=i + 1,
                page_end=i + 1,
                embedding=v,
            )
            for i, (t, v) in enumerate(zip(TEXTS, vecs, strict=True))
        )
        await s.commit()
        return doc.id


async def test_text_search_matches_any_term_and_stems() -> None:
    await _seed()
    async with SessionLocal() as s:
        hits = await text_search(s, USER, "how long is the waiting period for diseases?", 5)
        assert hits[0].text.startswith("Pre-existing diseases")
        assert hits[0].text_score and 0 < hits[0].text_score < 1
        # stemming: "renewal" matches "renewed"
        renew = await text_search(s, USER, "renewal", 5)
        assert [h.page_start for h in renew] == [4]
        assert await text_search(s, "test-someone-else", "renewal", 5) == []


@pytest.mark.parametrize("mode", ["vector", "hybrid", "hybrid_rerank"])
async def test_modes_return_top_k_with_scores(mode: str) -> None:
    doc_id = await _seed()
    settings = Settings(top_k=2, embedding_provider="fake", llm_provider="fake")
    async with SessionLocal() as s:
        out = await retrieve(
            session=s,
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            settings=settings,
            user_id=USER,
            query="ambulance charges reimbursed",
            document_ids=[doc_id],
            mode=mode,
        )
        await s.execute(delete(Document).where(Document.id == doc_id))
        await s.commit()
    assert len(out) == 2
    assert out[0].text.startswith("Ambulance")
    assert all(r.vector_score is not None for r in out)
    if mode != "vector":
        assert out[0].rrf_score is not None
    if mode == "hybrid_rerank":
        assert out[0].rerank_score == 1.0
