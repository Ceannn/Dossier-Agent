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
    openai_response_cache_backend: str = os.getenv("OPENAI_RESPONSE_CACHE_BACKEND", "sqlite")
    openai_response_cache_path: str = os.getenv("OPENAI_RESPONSE_CACHE_PATH", ".dossier/provider_cache.sqlite3")
    openai_response_cache_ttl_hours: float = float(os.getenv("OPENAI_RESPONSE_CACHE_TTL_HOURS", "168"))
    openai_provider_pricing_json: str | None = os.getenv("OPENAI_PROVIDER_PRICING_JSON") or None
    openai_provider_replay_mode: str = os.getenv("OPENAI_PROVIDER_REPLAY_MODE", "record")
    openai_provider_replay_path: str = os.getenv("OPENAI_PROVIDER_REPLAY_PATH", ".dossier/provider_replay.sqlite3")
    provider_profile: str = os.getenv("DOSSIER_PROVIDER_PROFILE", "balanced")
    conflict_judge_workers: int = int(os.getenv("DOSSIER_CONFLICT_JUDGE_WORKERS", "4"))
    retrieval_mode: str = os.getenv("DOSSIER_RETRIEVAL_MODE", "fake")
    web_extractor: str = os.getenv("DOSSIER_WEB_EXTRACTOR", "trafilatura")
    repair_max_rounds: int = int(os.getenv("DOSSIER_REPAIR_MAX_ROUNDS", "1"))
    tool_router_mode: str = os.getenv("DOSSIER_TOOL_ROUTER_MODE", "deterministic")
    repair_official_sources_only: bool = os.getenv("DOSSIER_REPAIR_OFFICIAL_SOURCES_ONLY", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    worker_concurrency: int = int(os.getenv("DOSSIER_WORKER_CONCURRENCY", "2"))
    max_active_jobs: int = int(os.getenv("DOSSIER_MAX_ACTIVE_JOBS", "4"))
    queue_lease_timeout_seconds: int = int(os.getenv("DOSSIER_QUEUE_LEASE_TIMEOUT_SECONDS", "900"))
    queue_max_attempts: int = int(os.getenv("DOSSIER_QUEUE_MAX_ATTEMPTS", "3"))
    vector_store_backend: str = os.getenv("DOSSIER_VECTOR_STORE_BACKEND", "sqlite")
    vector_store_path: str = os.getenv("DOSSIER_VECTOR_STORE_PATH", ".dossier/vector_store.sqlite3")
    vector_embedding_model: str = os.getenv("DOSSIER_VECTOR_EMBEDDING_MODEL", "deterministic-hash-embedding")
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))


def get_settings() -> Settings:
    return Settings()
