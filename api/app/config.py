"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every value can be overridden via env var."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "PolicyLens"
    environment: str = "dev"
    database_url: str = "postgresql+asyncpg://policylens:policylens@localhost:5432/policylens"

    # Storage
    storage_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 20

    # Embeddings
    embedding_provider: str = "gemini"  # gemini | fake
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    embedding_batch_size: int = 64
    gemini_api_key: str = ""

    # Generation
    llm_provider: str = "gemini"  # gemini | fake
    llm_model: str = "gemini-2.5-flash"
    top_k: int = 6
    # Below this cosine similarity on the best chunk we refuse without calling the LLM.
    min_retrieval_score: float = 0.45

    # Chunking (approximate tokens; 1 token ~= 4 chars)
    chunk_tokens: int = 800
    chunk_overlap_tokens: int = 120


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()
