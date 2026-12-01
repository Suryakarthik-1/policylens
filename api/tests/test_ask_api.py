"""Integration: ingest a PDF, then /ask with a mocked LLM (needs Postgres)."""

import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest

from app.config import Settings, get_settings
from app.main import app
from app.providers.llm import FakeLLM

pytestmark = pytest.mark.usefixtures("db_ready")
H = {"X-User-Id": "test-ask"}


def responder(system: str, prompt: str, is_json: bool) -> str:
    """Cite the source that mentions cosmetic surgery, but only if that was asked."""
    m = re.search(r'<source id="(\d+)"[^>]*>[^<]*Cosmetic surgery is not covered', prompt)
    if not m or "cosmetic" not in prompt.split("Question:")[-1].lower():
        return json.dumps({"answer": "Not found.", "confidence": 0.1, "answerable": False})
    n = int(m[1])
    return json.dumps(
        {
            "answer": f"No, cosmetic surgery is not covered [{n}].",
            "confidence": 0.92,
            "answerable": True,
            "citations": [{"source": n, "quote": "Cosmetic surgery is not covered"}],
        }
    )


async def test_ask_returns_cited_answer_and_refuses_off_topic(
    policy_pdf: bytes, tmp_storage: Path
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        storage_dir=tmp_storage, min_retrieval_score=0.05, embedding_provider="fake"
    )
    try:
        async with app.router.lifespan_context(app):
            app.state.llm = FakeLLM(responder)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                files = {"files": ("policy.pdf", policy_pdf, "application/pdf")}
                [up] = (await c.post("/documents", files=files, headers=H)).json()
                doc_id = up["document"]["id"]
                for _ in range(50):
                    if (await c.get(f"/documents/{doc_id}", headers=H)).json()["status"] == "ready":
                        break
                    await asyncio.sleep(0.1)

                r = await c.post(
                    "/ask", json={"question": "Is cosmetic surgery covered?"}, headers=H
                )
                body = r.json()
                assert r.status_code == 200, body
                assert body["answerable"] is True
                [cit] = body["citations"]
                assert cit["document_id"] == doc_id and cit["page"] == 3
                assert len(body["sources"]) >= 1 and body["sources"][0]["score"] > 0

                r = await c.post(
                    "/ask", json={"question": "What is the capital of France?"}, headers=H
                )
                assert r.json()["answerable"] is False
                assert r.json()["answer"] == "I couldn't find this in your documents."

                # another user sees nothing
                r = await c.post(
                    "/ask",
                    json={"question": "Is cosmetic surgery covered?"},
                    headers={"X-User-Id": "test-nobody"},
                )
                assert r.json()["refusal_reason"] == "no_documents"
    finally:
        app.dependency_overrides.clear()
