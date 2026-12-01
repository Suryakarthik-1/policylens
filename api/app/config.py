"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every value can be overridden via env var."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "PolicyLens"
    environment: str = "dev"
    database_url: str = "postgresql+asyncpg://policylens:policylens@localhost:5432/policylens"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()
