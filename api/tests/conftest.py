"""Shared fixtures: synthetic PDFs and an isolated DB-backed app."""

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pymupdf
import pytest

os.environ.setdefault("EMBEDDING_PROVIDER", "fake")


def make_pdf(pages: list[str]) -> bytes:
    """Build a small text PDF, one string per page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data: bytes = doc.tobytes()
    doc.close()
    return data


POLICY_PAGES = [
    "ACME INSURANCE LTD\nSECTION 1 DEFINITIONS\nAccident means a sudden, unforeseen event.\n"
    "Hospitalisation means admission for at least 24 consecutive hours.\nPage 1 of 3",
    "ACME INSURANCE LTD\nSECTION 2 COVERAGE\nThe sum insured is Rs 5,00,000 per policy year. "
    "Room rent is covered up to 1% of the sum insured per day.\nPage 2 of 3",
    "ACME INSURANCE LTD\nSECTION 3 EXCLUSIONS\nCosmetic surgery is not covered. "
    "Injuries from adventure sports are excluded.\nPage 3 of 3",
]


@pytest.fixture
def policy_pdf() -> bytes:
    return make_pdf(POLICY_PAGES)


@pytest.fixture
def tmp_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    from app.config import get_settings

    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


async def _db_available() -> bool:
    from sqlalchemy import text

    from app.db import engine

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1 FROM documents LIMIT 1"))
        return True
    except Exception:
        return False


@pytest.fixture
async def db_ready() -> AsyncIterator[None]:
    """Skip DB tests when Postgres isn't up/migrated; clean tables afterwards."""
    if not await _db_available():
        pytest.skip("Postgres with migrations not available")
    from sqlalchemy import text

    from app.db import engine

    yield
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM documents WHERE user_id LIKE 'test-%'"))
    await engine.dispose()
