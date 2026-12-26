"""Configuration de l'API, lue depuis l'environnement et le fichier .env (pydantic-settings).

Les réglages du moteur RAG (Qdrant, modèles) restent dans `rag/config.py` : on ne les duplique pas.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "anthropic", "mistral", "ollama", "fake"]


def to_async_url(url: str) -> str:
    """Force le pilote asynchrone : postgresql:// ou postgres:// -> postgresql+asyncpg://."""
    for prefix in ("postgresql+psycopg2://", "postgresql+psycopg://", "postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix):]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = "development"
    log_level: str = "INFO"

    # --- PostgreSQL (historique des conversations) ---
    database_url: str = Field(
        "postgresql+asyncpg://appuser:change_me@localhost:5432/federateur_dev",
        description="URL SQLAlchemy ; un préfixe postgresql:// est converti en +asyncpg.",
    )
    db_echo: bool = False

    # --- RAG ---
    rag_collection: str | None = Field(
        None, description="Collection Qdrant ; par défaut QDRANT_COLLECTION_NAME (rag/config.py)."
    )
    rag_candidates: int = Field(20, ge=1, le=100)
    max_context_tokens: int = Field(6000, ge=500)
    warmup_on_startup: bool = Field(
        True, description="Charge embedder, reranker et index BM25 au démarrage (lifespan)."
    )

    # --- LLM ---
    llm_provider: LLMProvider = "fake"
    llm_model: str | None = None
    llm_max_tokens: int = Field(1024, ge=64)
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    mistral_api_key: SecretStr | None = None
    ollama_base_url: str = Field("http://localhost:11434", description="Serveur Ollama local.")

    # --- SSE ---
    sse_ping_seconds: int = Field(15, ge=0, description="Keep-alive SSE (0 = désactivé).")

    # --- Frontend (CORS) ---
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        description="Origines autorisées à appeler l'API depuis un navigateur (frontend React).",
    )

    # --- Traces MLOps ---
    trace_file: str | None = Field(
        "logs/traces.jsonl",
        description="Une ligne JSON par requête (latences, chunks avant/après rerank).",
    )

    @field_validator("database_url")
    @classmethod
    def _async_driver(cls, value: str) -> str:
        return to_async_url(value)

    @field_validator("rag_collection", "llm_model", "trace_file", mode="before")
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _lower(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    def api_key_for(self, provider: str) -> str | None:
        secret = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "mistral": self.mistral_api_key,
        }.get(provider)
        value = secret.get_secret_value().strip() if secret else ""
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
