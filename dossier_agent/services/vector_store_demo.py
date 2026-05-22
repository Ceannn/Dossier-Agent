from __future__ import annotations

from typing import Any

from dossier_agent.config import Settings
from dossier_agent.models import VectorChunkInput
from dossier_agent.services.vector_store import build_vector_store


def run_vector_db_demo(path: str = "/tmp/dossier_vector_demo.sqlite3") -> dict[str, Any]:
    store = build_vector_store(
        Settings(
            vector_store_path=path,
            vector_embedding_model="deterministic-hash-embedding-demo",
        )
    )
    store.delete_by_tenant(tenant_id="tenant-a")
    store.delete_by_tenant(tenant_id="tenant-b")
    chunks = [
        VectorChunkInput(
            tenant_id="tenant-a",
            chunk_id="A-SEC-1",
            source_id="sec-2025",
            source_uri="sec://company-a/10-k/2025",
            text="Company A annual revenue grew 12% in FY2025 while net income declined 4%.",
            metadata={"company": "A", "year": 2025, "source_type": "sec", "filing": "10-K"},
        ),
        VectorChunkInput(
            tenant_id="tenant-a",
            chunk_id="A-NEWS-1",
            source_id="news-2025",
            source_uri="news://company-a/customer-risk",
            text="Company A faces customer concentration risk after two customers represented 41% of revenue.",
            metadata={"company": "A", "year": 2025, "source_type": "news", "filing": ""},
        ),
        VectorChunkInput(
            tenant_id="tenant-b",
            chunk_id="B-SEC-1",
            source_id="sec-2025",
            source_uri="sec://company-b/10-k/2025",
            text="Company B revenue declined 8% in FY2025 as renewals weakened.",
            metadata={"company": "B", "year": 2025, "source_type": "sec", "filing": "10-K"},
        ),
    ]
    store.upsert(chunks)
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
    retrieved_ids = {item.chunk_id for item in filtered.hits}
    recall_at_k = round(len(retrieved_ids & recall_gold) / len(recall_gold), 4)
    return {
        "embedding_model": filtered.embedding_model,
        "production_recommendation": "pgvector with metadata filters and tenant-scoped row policies",
        "recall_at_k": recall_at_k,
        "metadata_filter_results": [item.model_dump(mode="json") for item in filtered.hits],
        "tenant_isolation_results": [item.model_dump(mode="json") for item in cross_tenant.hits],
        "stale_chunk_ids": stale,
        "deleted_chunks": deleted,
        "after_delete_results": [item.model_dump(mode="json") for item in after_delete.hits],
        "citation_lineage": [
            {
                "chunk_id": item.chunk_id,
                "source_uri": item.source_uri,
                "source_chunk_id": item.source_chunk_id,
                "metadata": item.metadata,
            }
            for item in filtered.hits
        ],
        "stats": store.stats().model_dump(mode="json"),
    }
