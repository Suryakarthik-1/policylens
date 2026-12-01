"""FastAPI entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.config import get_settings
from app.db import SessionLocal
from app.providers.embeddings import get_embedder

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build long-lived dependencies once per process."""
    app.state.sessionmaker = SessionLocal
    app.state.embedder = get_embedder(settings)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.include_router(documents_router)


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness probe used by Docker, CI and the hosting platform."""
    return {"status": "ok", "env": settings.environment}
