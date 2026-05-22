from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


VECTOR_DIM = 64


def deterministic_embedding(text: str, dim: int = VECTOR_DIM) -> list[float]:
    vector = [0.0] * dim
    for raw in text.lower().split():
        token = "".join(ch for ch in raw if ch.isalnum())
        if not token:
            continue
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [round(value / norm, 6) for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


@dataclass
class VectorSearchResult:
    chunk_id: str
    tenant_id: str
    source_id: str
    source_uri: str
    text: str
    score: float
    metadata: dict[str, Any]
    source_chunk_id: str


class SQLiteVectorStoreDemo:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tenant_id, chunk_id)
                )
                """
            )
            conn.commit()

    def upsert_chunk(
        self,
        *,
        tenant_id: str,
        chunk_id: str,
        source_id: str,
        source_uri: str,
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        embedding = deterministic_embedding(text)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vector_chunks (
                    tenant_id, chunk_id, source_id, source_uri, text_hash, text, embedding_json, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, chunk_id) DO UPDATE SET
                    source_id = excluded.source_id,
                    source_uri = excluded.source_uri,
                    text_hash = excluded.text_hash,
                    text = excluded.text,
                    embedding_json = excluded.embedding_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    tenant_id,
                    chunk_id,
                    source_id,
                    source_uri,
                    text_hash,
                    text,
                    json.dumps(embedding),
                    json.dumps(metadata, sort_keys=True),
                ),
            )
            conn.commit()

    def delete_by_source(self, *, tenant_id: str, source_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM vector_chunks WHERE tenant_id = ? AND source_id = ?",
                (tenant_id, source_id),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def delete_by_tenant(self, *, tenant_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM vector_chunks WHERE tenant_id = ?", (tenant_id,))
            conn.commit()
            return int(cursor.rowcount or 0)

    def stale_chunks(self, *, tenant_id: str, source_id: str, current_text_by_chunk: dict[str, str]) -> list[str]:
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

    def query(
        self,
        *,
        tenant_id: str,
        query_text: str,
        top_k: int = 3,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        query_embedding = deterministic_embedding(query_text)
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
        results: list[VectorSearchResult] = []
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            if any(metadata.get(key) != value for key, value in metadata_filter.items()):
                continue
            embedding = json.loads(row["embedding_json"])
            results.append(
                VectorSearchResult(
                    chunk_id=row["chunk_id"],
                    tenant_id=row["tenant_id"],
                    source_id=row["source_id"],
                    source_uri=row["source_uri"],
                    text=row["text"],
                    score=round(cosine_similarity(query_embedding, embedding), 6),
                    metadata=metadata,
                    source_chunk_id=row["chunk_id"],
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]


def run_vector_db_demo(path: str = "/tmp/dossier_vector_demo.sqlite3") -> dict[str, Any]:
    store = SQLiteVectorStoreDemo(path)
    store.delete_by_tenant(tenant_id="tenant-a")
    store.delete_by_tenant(tenant_id="tenant-b")
    chunks = [
        {
            "tenant_id": "tenant-a",
            "chunk_id": "A-SEC-1",
            "source_id": "sec-2025",
            "source_uri": "sec://company-a/10-k/2025",
            "text": "Company A annual revenue grew 12% in FY2025 while net income declined 4%.",
            "metadata": {"company": "A", "year": 2025, "source_type": "sec", "filing": "10-K"},
        },
        {
            "tenant_id": "tenant-a",
            "chunk_id": "A-NEWS-1",
            "source_id": "news-2025",
            "source_uri": "news://company-a/customer-risk",
            "text": "Company A faces customer concentration risk after two customers represented 41% of revenue.",
            "metadata": {"company": "A", "year": 2025, "source_type": "news", "filing": ""},
        },
        {
            "tenant_id": "tenant-b",
            "chunk_id": "B-SEC-1",
            "source_id": "sec-2025",
            "source_uri": "sec://company-b/10-k/2025",
            "text": "Company B revenue declined 8% in FY2025 as renewals weakened.",
            "metadata": {"company": "B", "year": 2025, "source_type": "sec", "filing": "10-K"},
        },
    ]
    for chunk in chunks:
        store.upsert_chunk(**chunk)

    filtered = store.query(
        tenant_id="tenant-a",
        query_text="annual revenue net income FY2025",
        metadata_filter={"source_type": "sec"},
    )
    cross_tenant = store.query(
        tenant_id="tenant-b",
        query_text="Company A customer concentration revenue",
    )
    stale = store.stale_chunks(
        tenant_id="tenant-a",
        source_id="sec-2025",
        current_text_by_chunk={"A-SEC-1": "Company A annual revenue grew 10% in FY2025."},
    )
    deleted = store.delete_by_source(tenant_id="tenant-a", source_id="news-2025")
    after_delete = store.query(tenant_id="tenant-a", query_text="customer concentration")
    recall_gold = {"A-SEC-1"}
    retrieved_ids = {item.chunk_id for item in filtered}
    recall_at_k = round(len(retrieved_ids & recall_gold) / len(recall_gold), 4)
    return {
        "embedding_model": "deterministic-hash-embedding-demo",
        "production_recommendation": "pgvector with metadata filters and tenant-scoped row policies",
        "recall_at_k": recall_at_k,
        "metadata_filter_results": [item.__dict__ for item in filtered],
        "tenant_isolation_results": [item.__dict__ for item in cross_tenant],
        "stale_chunk_ids": stale,
        "deleted_chunks": deleted,
        "after_delete_results": [item.__dict__ for item in after_delete],
        "citation_lineage": [
            {
                "chunk_id": item.chunk_id,
                "source_uri": item.source_uri,
                "source_chunk_id": item.source_chunk_id,
                "metadata": item.metadata,
            }
            for item in filtered
        ],
    }
