"""FastAPI entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.ask import router as ask_router
from app.api.documents import router as documents_router
from app.config import get_settings
from app.db import SessionLocal
from app.providers.embeddings import get_embedder
from app.providers.llm import LLMUnavailableError, get_llm
from app.providers.rerank import get_reranker

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build long-lived dependencies once per process."""
    app.state.sessionmaker = SessionLocal
    app.state.embedder = get_embedder(settings)
    app.state.llm = get_llm(settings)
    app.state.reranker = get_reranker(settings)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(documents_router)
app.include_router(ask_router)


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
    """Upstream model overloaded: tell the client to retry instead of a bare 500."""
    return JSONResponse(
        {"detail": "The AI model is busy right now. Please try again in a moment."},
        status_code=503,
        headers={"Retry-After": "10"},
    )


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness probe used by Docker, CI and the hosting platform."""
    return {"status": "ok", "env": settings.environment}
