from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Protocol

from psycopg.rows import dict_row

from dossier_agent.config import Settings
from dossier_agent.db import get_connection
from dossier_agent.models import ProviderCacheStats, utcnow


class ProviderCacheStore(Protocol):
    backend: str

    def get(self, cache_key: str) -> str | None: ...

    def set(self, cache_key: str, response_text: str) -> None: ...

    def stats(self) -> ProviderCacheStats: ...


class NullProviderCacheStore:
    backend = "off"

    def get(self, cache_key: str) -> str | None:
        return None

    def set(self, cache_key: str, response_text: str) -> None:
        return None

    def stats(self) -> ProviderCacheStats:
        return ProviderCacheStats(backend=self.backend)


@dataclass
class MemoryProviderCacheStore:
    max_items: int = 512
    ttl_hours: float = 168

    def __post_init__(self) -> None:
        self.backend = "memory"
        self._items: OrderedDict[str, tuple[str, object, int, object | None]] = OrderedDict()
        self._lock = Lock()
        self._misses = 0

    def get(self, cache_key: str) -> str | None:
        now = utcnow()
        with self._lock:
            item = self._items.get(cache_key)
            if item is None:
                self._misses += 1
                return None
            response_text, expires_at, hit_count, _ = item
            if expires_at is not None and now >= expires_at:
                self._items.pop(cache_key, None)
                self._misses += 1
                return None
            self._items[cache_key] = (response_text, expires_at, hit_count + 1, now)
            self._items.move_to_end(cache_key)
            return response_text

    def set(self, cache_key: str, response_text: str) -> None:
        if self.max_items <= 0:
            return
        expires_at = utcnow() + timedelta(hours=self.ttl_hours)
        with self._lock:
            self._items[cache_key] = (response_text, expires_at, 0, None)
            self._items.move_to_end(cache_key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def stats(self) -> ProviderCacheStats:
        with self._lock:
            hits = sum(hit_count for _, _, hit_count, _ in self._items.values())
            last_hit_at = max((last_hit for _, _, _, last_hit in self._items.values() if last_hit), default=None)
            total = hits + self._misses
            return ProviderCacheStats(
                backend=self.backend,
                entries=len(self._items),
                hits=hits,
                misses=self._misses,
                hit_rate=round((hits / total) * 100.0, 2) if total else 0.0,
                last_hit_at=last_hit_at,
            )


class SQLiteProviderCacheStore:
    backend = "sqlite"

    def __init__(self, path: str, ttl_hours: float = 168) -> None:
        self.path = Path(path).expanduser()
        self.ttl_hours = ttl_hours
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    response_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    last_hit_at TEXT,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> str | None:
        now = utcnow()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT cache_key, response_text, expires_at FROM provider_cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            expires_at = row["expires_at"]
            if expires_at and now >= datetime.fromisoformat(expires_at):
                conn.execute("DELETE FROM provider_cache_entries WHERE cache_key = ?", (cache_key,))
                conn.commit()
                return None
            conn.execute(
                """
                UPDATE provider_cache_entries
                SET last_hit_at = ?, hit_count = hit_count + 1
                WHERE cache_key = ?
                """,
                (now.isoformat(), cache_key),
            )
            conn.commit()
            return str(row["response_text"])

    def set(self, cache_key: str, response_text: str) -> None:
        now = utcnow()
        expires_at = now + timedelta(hours=self.ttl_hours)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provider_cache_entries (cache_key, response_text, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    response_text = excluded.response_text,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, response_text, now.isoformat(), expires_at.isoformat() if expires_at else None),
            )
            conn.commit()

    def stats(self) -> ProviderCacheStats:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hit_count), 0) AS hits,
                       MAX(last_hit_at) AS last_hit_at
                FROM provider_cache_entries
                """
            ).fetchone()
        hits = int(row["hits"] or 0)
        return ProviderCacheStats(
            backend=self.backend,
            entries=int(row["entries"] or 0),
            hits=hits,
            misses=0,
            hit_rate=100.0 if hits else 0.0,
            last_hit_at=datetime.fromisoformat(row["last_hit_at"]) if row["last_hit_at"] else None,
        )


class PostgresProviderCacheStore:
    backend = "postgres"

    def __init__(self, settings: Settings, ttl_hours: float = 168) -> None:
        self.settings = settings
        self.ttl_hours = ttl_hours

    def get(self, cache_key: str) -> str | None:
        now = utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT response_text, expires_at
                FROM provider_cache_entries
                WHERE cache_key = %s
                """,
                (cache_key,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            if row["expires_at"] and now >= row["expires_at"]:
                cur.execute("DELETE FROM provider_cache_entries WHERE cache_key = %s", (cache_key,))
                conn.commit()
                return None
            cur.execute(
                """
                UPDATE provider_cache_entries
                SET last_hit_at = %s, hit_count = hit_count + 1
                WHERE cache_key = %s
                """,
                (now, cache_key),
            )
            conn.commit()
            return row["response_text"]

    def set(self, cache_key: str, response_text: str) -> None:
        now = utcnow()
        expires_at = now + timedelta(hours=self.ttl_hours)
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO provider_cache_entries (cache_key, response_text, created_at, expires_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (cache_key)
                DO UPDATE SET
                    response_text = EXCLUDED.response_text,
                    created_at = EXCLUDED.created_at,
                    expires_at = EXCLUDED.expires_at
                """,
                (cache_key, response_text, now, expires_at),
            )
            conn.commit()

    def stats(self) -> ProviderCacheStats:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hit_count), 0) AS hits,
                       MAX(last_hit_at) AS last_hit_at
                FROM provider_cache_entries
                """
            )
            row = cur.fetchone()
        hits = int(row["hits"] or 0)
        return ProviderCacheStats(
            backend=self.backend,
            entries=int(row["entries"] or 0),
            hits=hits,
            misses=0,
            hit_rate=100.0 if hits else 0.0,
            last_hit_at=row["last_hit_at"],
        )


def build_provider_cache_store(settings: Settings) -> ProviderCacheStore:
    backend = settings.openai_response_cache_backend.lower().strip()
    if backend == "off":
        return NullProviderCacheStore()
    if backend == "memory":
        return MemoryProviderCacheStore(
            max_items=settings.openai_response_cache_max_items,
            ttl_hours=settings.openai_response_cache_ttl_hours,
        )
    if backend == "postgres":
        return PostgresProviderCacheStore(settings, ttl_hours=settings.openai_response_cache_ttl_hours)
    return SQLiteProviderCacheStore(
        path=settings.openai_response_cache_path,
        ttl_hours=settings.openai_response_cache_ttl_hours,
    )


def load_pricing_config(raw_json: str | None) -> dict[str, dict[str, float]]:
    if not raw_json:
        return {}
    payload = json.loads(raw_json)
    if not isinstance(payload, dict):
        raise ValueError("OPENAI_PROVIDER_PRICING_JSON must be a JSON object.")
    return payload


def estimate_cost_usd(
    pricing: dict[str, dict[str, float]],
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float | None:
    if prompt_tokens is None and completion_tokens is None:
        return None
    model_pricing = pricing.get(model) or pricing.get("*")
    if not model_pricing:
        return None
    prompt = prompt_tokens or 0
    completion = completion_tokens or 0
    input_rate = model_pricing.get("input_per_1m", model_pricing.get("prompt_per_1m", 0.0))
    output_rate = model_pricing.get("output_per_1m", model_pricing.get("completion_per_1m", 0.0))
    return round((prompt / 1_000_000 * input_rate) + (completion / 1_000_000 * output_rate), 8)
