"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_API_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime configuration. Every value can be overridden via env var."""

    # api/.env is found regardless of the working directory (API, tests, eval).
    model_config = SettingsConfigDict(env_file=(_API_DIR / ".env", ".env"), extra="ignore")

    app_name: str = "PolicyLens"
    environment: str = "dev"
    # Web origins allowed to call the API (JSON list in env).
    cors_origins: list[str] = ["http://localhost:3000"]
    database_url: str = "postgresql+asyncpg://policylens:policylens@localhost:5432/policylens"

    # Storage
    storage_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 20

    # Embeddings
    # jina (API, default) | local (runs on this machine) | gemini | fake
    embedding_provider: str = "jina"
    embedding_model: str = "jina-embeddings-v5-text-small"
    jina_api_key: str = ""
    embedding_dim: int = 768
    embedding_batch_size: int = 64
    # Texts per minute sent to the embedding API (Gemini free tier: 100).
    embedding_rpm: int = 90
    # Estimated tokens per minute (Gemini free tier: 30,000).
    embedding_tpm: int = 25000
    gemini_api_key: str = ""  # only for the optional gemini providers

    # Generation
    llm_provider: str = "openai"  # openai (any OpenAI-compatible API) | gemini | fake
    # OpenAI-compatible endpoint (OpenAI, DeepSeek, Groq, local vLLM/Ollama...)
    openai_api_key: str = ""
    openai_base_url: str | None = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    # Gemini only: tried in order when the primary model is overloaded (503/429).
    llm_fallback_models: list[str] = ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
    top_k: int = 6
    # vector | hybrid | hybrid_rerank  (ablations in eval/)
    retrieval_mode: str = "hybrid_rerank"
    candidate_k: int = 30  # per retriever, before fusion
    rerank_pool: int = 20  # fused candidates sent to the re-ranker
    rrf_k: int = 60
    # jina (API, default) | cohere (API) | cross_encoder (local) | none
    reranker: str = "jina"
    jina_rerank_model: str = "jina-reranker-v3.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v3.5"
    # Below this cosine similarity on the best chunk we refuse without calling the LLM.
    min_retrieval_score: float = 0.45

    # Chunking (approximate tokens; 1 token ~= 4 chars)
    chunk_tokens: int = 800
    chunk_overlap_tokens: int = 120


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()
