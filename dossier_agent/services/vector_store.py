from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from dossier_agent.config import Settings
from dossier_agent.models import VectorChunkInput, VectorSearchHit, VectorSearchResponse, VectorStoreStats


VECTOR_DIM = 64


class EmbeddingProvider(Protocol):
    model: str

    def embed(self, text: str) -> list[float]: ...


class DeterministicHashEmbeddingProvider:
    def __init__(self, model: str = "deterministic-hash-embedding", dim: int = VECTOR_DIM) -> None:
        self.model = model
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for raw in text.lower().split():
            token = "".join(ch for ch in raw if ch.isalnum())
            if not token:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [round(value / norm, 6) for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


class VectorStore(Protocol):
    backend: str
    embedding_model: str

    def upsert(self, chunks: list[VectorChunkInput]) -> int: ...

    def query(self, tenant_id: str, query_text: str, top_k: int = 5, metadata_filter: dict[str, Any] | None = None) -> VectorSearchResponse: ...

    def delete_by_source(self, tenant_id: str, source_id: str) -> int: ...

    def delete_by_tenant(self, tenant_id: str) -> int: ...

    def stale_chunks(self, tenant_id: str, source_id: str, current_text_by_chunk: dict[str, str]) -> list[str]: ...

    def stats(self) -> VectorStoreStats: ...


class SQLiteVectorStore:
    backend = "sqlite"

    def __init__(self, path: str, embedding_provider: EmbeddingProvider) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_provider.model
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_chunks (
                    tenant_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tenant_id, chunk_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_vector_chunks_tenant_source ON vector_chunks(tenant_id, source_id)")
            conn.commit()

    def upsert(self, chunks: list[VectorChunkInput]) -> int:
        with self._connect() as conn:
            for chunk in chunks:
                text_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
                embedding = self.embedding_provider.embed(chunk.text)
                conn.execute(
                    """
                    INSERT INTO vector_chunks (
                        tenant_id, chunk_id, source_id, source_uri, text_hash, text,
                        embedding_json, metadata_json, embedding_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, chunk_id) DO UPDATE SET
                        source_id = excluded.source_id,
                        source_uri = excluded.source_uri,
                        text_hash = excluded.text_hash,
                        text = excluded.text,
                        embedding_json = excluded.embedding_json,
                        metadata_json = excluded.metadata_json,
                        embedding_model = excluded.embedding_model,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        chunk.tenant_id,
                        chunk.chunk_id,
                        chunk.source_id,
                        chunk.source_uri,
                        text_hash,
                        chunk.text,
                        json.dumps(embedding),
                        json.dumps(chunk.metadata, sort_keys=True),
                        self.embedding_model,
                    ),
                )
            conn.commit()
        return len(chunks)

    def query(self, tenant_id: str, query_text: str, top_k: int = 5, metadata_filter: dict[str, Any] | None = None) -> VectorSearchResponse:
        query_embedding = self.embedding_provider.embed(query_text)
        metadata_filter = metadata_filter or {}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tenant_id, chunk_id, source_id, source_uri, text, embedding_json, metadata_json
                FROM vector_chunks
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()
        hits: list[VectorSearchHit] = []
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            if any(metadata.get(key) != value for key, value in metadata_filter.items()):
                continue
            score = cosine_similarity(query_embedding, json.loads(row["embedding_json"]))
            hits.append(
                VectorSearchHit(
                    chunk_id=row["chunk_id"],
                    tenant_id=row["tenant_id"],
                    source_id=row["source_id"],
                    source_uri=row["source_uri"],
                    text=row["text"],
                    score=round(score, 6),
                    metadata=metadata,
                    source_chunk_id=row["chunk_id"],
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return VectorSearchResponse(
            backend=self.backend,
            embedding_model=self.embedding_model,
            hits=hits[:top_k],
        )

    def delete_by_source(self, tenant_id: str, source_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM vector_chunks WHERE tenant_id = ? AND source_id = ?",
                (tenant_id, source_id),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def delete_by_tenant(self, tenant_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM vector_chunks WHERE tenant_id = ?", (tenant_id,))
            conn.commit()
            return int(cursor.rowcount or 0)

    def stale_chunks(self, tenant_id: str, source_id: str, current_text_by_chunk: dict[str, str]) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, text_hash FROM vector_chunks WHERE tenant_id = ? AND source_id = ?",
                (tenant_id, source_id),
            ).fetchall()
        stale: list[str] = []
        for row in rows:
            current_text = current_text_by_chunk.get(row["chunk_id"])
            if current_text is None:
                stale.append(str(row["chunk_id"]))
                continue
            current_hash = hashlib.sha256(current_text.encode("utf-8")).hexdigest()
            if current_hash != row["text_hash"]:
                stale.append(str(row["chunk_id"]))
        return stale

    def stats(self) -> VectorStoreStats:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS chunk_count,
                       COUNT(DISTINCT tenant_id) AS tenant_count,
                       COUNT(DISTINCT source_id) AS source_count
                FROM vector_chunks
                """
            ).fetchone()
        return VectorStoreStats(
            backend=self.backend,
            embedding_model=self.embedding_model,
            chunk_count=int(row["chunk_count"] or 0),
            tenant_count=int(row["tenant_count"] or 0),
            source_count=int(row["source_count"] or 0),
        )


def build_vector_store(settings: Settings) -> VectorStore:
    embedding_provider = DeterministicHashEmbeddingProvider(model=settings.vector_embedding_model)
    return SQLiteVectorStore(settings.vector_store_path, embedding_provider)
