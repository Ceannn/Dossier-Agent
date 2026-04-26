from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(slots=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/dossier_agent"
    )
    llm_mode: str = os.getenv("DOSSIER_LLM_MODE", "fake")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    openai_reasoning_effort: str | None = os.getenv("OPENAI_REASONING_EFFORT") or None
    openai_audit_reasoning_effort: str | None = (
        os.getenv("OPENAI_AUDIT_REASONING_EFFORT") or os.getenv("OPENAI_REASONING_EFFORT") or None
    )
    openai_timeout_seconds: float = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "20"))
    openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "1"))
    openai_retry_backoff_seconds: float = float(os.getenv("OPENAI_RETRY_BACKOFF_SECONDS", "0.75"))
    openai_response_cache_max_items: int = int(os.getenv("OPENAI_RESPONSE_CACHE_MAX_ITEMS", "512"))
    provider_profile: str = os.getenv("DOSSIER_PROVIDER_PROFILE", "balanced")
    conflict_judge_workers: int = int(os.getenv("DOSSIER_CONFLICT_JUDGE_WORKERS", "4"))
    retrieval_mode: str = os.getenv("DOSSIER_RETRIEVAL_MODE", "fake")
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))


def get_settings() -> Settings:
    return Settings()
