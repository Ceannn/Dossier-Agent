from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Protocol

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from dossier_agent.config import Settings
from dossier_agent.db import get_connection
from dossier_agent.models import ProviderReplayRecord, ProviderReplayStats, utcnow


class ProviderReplayStore(Protocol):
    backend: str

    def get(self, request_hash: str) -> ProviderReplayRecord | None: ...

    def record(self, record: ProviderReplayRecord) -> ProviderReplayRecord: ...

    def stats(self) -> ProviderReplayStats: ...


class NullProviderReplayStore:
    backend = "off"

    def get(self, request_hash: str) -> ProviderReplayRecord | None:
        return None

    def record(self, record: ProviderReplayRecord) -> ProviderReplayRecord:
        return ProviderReplayRecord.model_validate(record.model_dump(mode="json"))

    def stats(self) -> ProviderReplayStats:
        return ProviderReplayStats(backend=self.backend)


@dataclass
class MemoryProviderReplayStore:
    def __post_init__(self) -> None:
        self.backend = "memory"
        self._items: dict[str, ProviderReplayRecord] = {}
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    def get(self, request_hash: str) -> ProviderReplayRecord | None:
        with self._lock:
            record = self._items.get(request_hash)
            if record is None:
                self._misses += 1
                return None
            self._hits += 1
            return ProviderReplayRecord.model_validate(record.model_dump(mode="json"))

    def record(self, record: ProviderReplayRecord) -> ProviderReplayRecord:
        stored = ProviderReplayRecord.model_validate(record.model_dump(mode="json"))
        with self._lock:
            self._items[stored.request_hash] = stored
        return ProviderReplayRecord.model_validate(stored.model_dump(mode="json"))

    def stats(self) -> ProviderReplayStats:
        with self._lock:
            total = self._hits + self._misses
            last_recorded = max((record.created_at for record in self._items.values()), default=None)
            return ProviderReplayStats(
                backend=self.backend,
                entries=len(self._items),
                hits=self._hits,
                misses=self._misses,
                hit_rate=round((self._hits / total) * 100.0, 2) if total else 0.0,
                last_recorded_at=last_recorded,
            )


class SQLiteProviderReplayStore:
    backend = "sqlite"

    def __init__(self, path: str) -> None:
        self.path = Path(path).expanduser()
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
                CREATE TABLE IF NOT EXISTS provider_replay_records (
                    request_hash TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    provider_profile TEXT NOT NULL DEFAULT '',
                    reasoning_effort TEXT NOT NULL DEFAULT '',
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    estimated_cost_usd REAL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_hit_at TEXT
                )
                """
            )
            conn.commit()

    def get(self, request_hash: str) -> ProviderReplayRecord | None:
        now = utcnow()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT request_hash, model, provider_profile, reasoning_effort, response_text,
                       prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at
                FROM provider_replay_records
                WHERE request_hash = ?
                """,
                (request_hash,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE provider_replay_records
                SET hit_count = hit_count + 1, last_hit_at = ?
                WHERE request_hash = ?
                """,
                (now.isoformat(), request_hash),
            )
            conn.commit()
        return ProviderReplayRecord.model_validate(dict(row))

    def record(self, record: ProviderReplayRecord) -> ProviderReplayRecord:
        stored = ProviderReplayRecord.model_validate(record.model_dump(mode="json"))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provider_replay_records (
                    request_hash, model, provider_profile, reasoning_effort, response_text,
                    prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(request_hash) DO UPDATE SET
                    model = excluded.model,
                    provider_profile = excluded.provider_profile,
                    reasoning_effort = excluded.reasoning_effort,
                    response_text = excluded.response_text,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    total_tokens = excluded.total_tokens,
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    created_at = excluded.created_at
                """,
                (
                    stored.request_hash,
                    stored.model,
                    stored.provider_profile,
                    stored.reasoning_effort,
                    stored.response_text,
                    stored.prompt_tokens,
                    stored.completion_tokens,
                    stored.total_tokens,
                    stored.estimated_cost_usd,
                    stored.created_at.isoformat(),
                ),
            )
            conn.commit()
        return ProviderReplayRecord.model_validate(stored.model_dump(mode="json"))

    def stats(self) -> ProviderReplayStats:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hit_count), 0) AS hits,
                       MAX(last_hit_at) AS last_hit_at,
                       MAX(created_at) AS last_recorded_at
                FROM provider_replay_records
                """
            ).fetchone()
        hits = int(row["hits"] or 0)
        return ProviderReplayStats(
            backend=self.backend,
            entries=int(row["entries"] or 0),
            hits=hits,
            misses=0,
            hit_rate=100.0 if hits else 0.0,
            last_hit_at=row["last_hit_at"],
            last_recorded_at=row["last_recorded_at"],
        )


class PostgresProviderReplayStore:
    backend = "postgres"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def get(self, request_hash: str) -> ProviderReplayRecord | None:
        now = utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT request_hash, model, provider_profile, reasoning_effort, response_text,
                       prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at
                FROM provider_replay_records
                WHERE request_hash = %s
                """,
                (request_hash,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute(
                """
                UPDATE provider_replay_records
                SET hit_count = hit_count + 1, last_hit_at = %s
                WHERE request_hash = %s
                """,
                (now, request_hash),
            )
            conn.commit()
        return ProviderReplayRecord.model_validate(row)

    def record(self, record: ProviderReplayRecord) -> ProviderReplayRecord:
        stored = ProviderReplayRecord.model_validate(record.model_dump(mode="json"))
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO provider_replay_records (
                    request_hash, model, provider_profile, reasoning_effort, response_text,
                    prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (request_hash)
                DO UPDATE SET
                    model = EXCLUDED.model,
                    provider_profile = EXCLUDED.provider_profile,
                    reasoning_effort = EXCLUDED.reasoning_effort,
                    response_text = EXCLUDED.response_text,
                    prompt_tokens = EXCLUDED.prompt_tokens,
                    completion_tokens = EXCLUDED.completion_tokens,
                    total_tokens = EXCLUDED.total_tokens,
                    estimated_cost_usd = EXCLUDED.estimated_cost_usd,
                    created_at = EXCLUDED.created_at
                """,
                (
                    stored.request_hash,
                    stored.model,
                    stored.provider_profile,
                    stored.reasoning_effort,
                    stored.response_text,
                    stored.prompt_tokens,
                    stored.completion_tokens,
                    stored.total_tokens,
                    stored.estimated_cost_usd,
                    stored.created_at,
                ),
            )
            conn.commit()
        return ProviderReplayRecord.model_validate(stored.model_dump(mode="json"))

    def stats(self) -> ProviderReplayStats:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hit_count), 0) AS hits,
                       MAX(last_hit_at) AS last_hit_at,
                       MAX(created_at) AS last_recorded_at
                FROM provider_replay_records
                """
            )
            row = cur.fetchone()
        hits = int(row["hits"] or 0)
        return ProviderReplayStats(
            backend=self.backend,
            entries=int(row["entries"] or 0),
            hits=hits,
            misses=0,
            hit_rate=100.0 if hits else 0.0,
            last_hit_at=row["last_hit_at"],
            last_recorded_at=row["last_recorded_at"],
        )


def build_provider_replay_store(settings: Settings) -> ProviderReplayStore:
    mode = settings.openai_provider_replay_mode.lower().strip()
    if mode == "off":
        return NullProviderReplayStore()
    if mode == "memory":
        return MemoryProviderReplayStore()
    if settings.openai_response_cache_backend.lower().strip() == "postgres":
        return PostgresProviderReplayStore(settings)
    return SQLiteProviderReplayStore(settings.openai_provider_replay_path)
