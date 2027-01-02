"""Central configuration via pydantic-settings.

Reads <repo>/.env (gitignored; see .env.example). Every module gets settings
through get_settings() so there is exactly one source of truth, and env
separation (dev/staging/prod) later is just a different .env file.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Qdrant (vector store) ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "rbi_master_directions"

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 64
    embedding_threads: int = 0  # 0 = let the BLAS library decide

    # --- Generation (LLM) ---
    gemini_api_key: str = ""  # required for /ask; free key at aistudio.google.com
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 60.0

    # --- Retrieval ---
    top_k: int = 5
    retrieval_mode: str = "dense"  # "dense" | "hybrid" | "rerank" — flip after eval wins
    hybrid_prefetch_limit: int = 50  # candidates per branch before RRF fusion

    # --- Reranking (funnel stage 2) ---
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 50  # how many hybrid candidates get rescored
    rerank_batch_size: int = 16  # low: 5.9 GB machine


@lru_cache
def get_settings() -> Settings:
    return Settings()
