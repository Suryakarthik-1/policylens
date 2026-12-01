"""Integration: upload -> background ingest -> chunks stored (needs Postgres)."""

import asyncio
from pathlib import Path

import httpx
import pytest
from sqlalchemy import func, select

from app.db import SessionLocal
from app.main import app
from app.models import Chunk

pytestmark = pytest.mark.usefixtures("db_ready")
HEADERS = {"X-User-Id": "test-user"}


async def _wait_ready(client: httpx.AsyncClient, doc_id: str) -> dict[str, object]:
    for _ in range(50):
        body: dict[str, object] = (await client.get(f"/documents/{doc_id}", headers=HEADERS)).json()
        if body["status"] in ("ready", "failed"):
            return body
        await asyncio.sleep(0.1)
    raise AssertionError("ingestion did not finish")


async def test_upload_ingests_and_dedupes(policy_pdf: bytes, tmp_storage: Path) -> None:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            files = {"files": ("policy.pdf", policy_pdf, "application/pdf")}
            r = await client.post("/documents", files=files, headers=HEADERS)
            assert r.status_code == 202, r.text
            [res] = r.json()
            assert res["duplicate"] is False
            doc = await _wait_ready(client, res["document"]["id"])
            assert doc["status"] == "ready", doc
            assert doc["num_pages"] == 3

            async with SessionLocal() as s:
                n = await s.scalar(
                    select(func.count()).where(Chunk.document_id == res["document"]["id"])
                )
                spans = (
                    await s.execute(
                        select(Chunk.page_start, Chunk.page_end).where(
                            Chunk.document_id == res["document"]["id"]
                        )
                    )
                ).all()
            assert n and n >= 1
            covered = {p for a, b in spans for p in range(a, b + 1)}
            assert covered == {1, 2, 3}

            again = await client.post("/documents", files=files, headers=HEADERS)
            assert again.json()[0]["duplicate"] is True

            other = await client.get(
                f"/documents/{res['document']['id']}", headers={"X-User-Id": "test-other"}
            )
            assert other.status_code == 404


async def test_rejects_non_pdf(tmp_storage: Path) -> None:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            r = await client.post(
                "/documents", files={"files": ("x.txt", b"hello", "text/plain")}, headers=HEADERS
            )
            assert r.status_code == 415
