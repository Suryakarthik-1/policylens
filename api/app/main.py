"""FastAPI entrypoint."""

from fastapi import FastAPI

from app.config import get_settings

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0")


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness probe used by Docker, CI and the hosting platform."""
    return {"status": "ok", "env": settings.environment}
