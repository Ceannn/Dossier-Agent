from __future__ import annotations

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import VectorChunkInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.vector_store import DeterministicHashEmbeddingProvider, SQLiteVectorStore
from dossier_agent.services.vector_store_demo import run_vector_db_demo
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def test_vector_store_demo_supports_metadata_filter_tenant_isolation_and_delete(tmp_path) -> None:
    report = run_vector_db_demo(path=str(tmp_path / "vectors.sqlite3"))

    assert report["recall_at_k"] == 1.0
    assert report["metadata_filter_results"]
    assert all(item["metadata"]["source_type"] == "sec" for item in report["metadata_filter_results"])
    assert all(item["tenant_id"] == "tenant-b" for item in report["tenant_isolation_results"])
    assert "A-SEC-1" in report["stale_chunk_ids"]
    assert report["deleted_chunks"] == 1
    assert all(item["source_id"] != "news-2025" for item in report["after_delete_results"])
    assert report["citation_lineage"][0]["source_uri"].startswith("sec://")


def test_vector_store_stale_detection_uses_text_hash(tmp_path) -> None:
    store = SQLiteVectorStore(str(tmp_path / "vectors.sqlite3"), DeterministicHashEmbeddingProvider())
    store.upsert(
        [
            VectorChunkInput(
                tenant_id="tenant-a",
                chunk_id="CH1",
                source_id="S1",
                source_uri="sec://a",
                text="Revenue grew 10%.",
                metadata={"source_type": "sec"},
            )
        ]
    )

    assert store.stale_chunks(tenant_id="tenant-a", source_id="S1", current_text_by_chunk={"CH1": "Revenue grew 10%."}) == []
    assert store.stale_chunks(tenant_id="tenant-a", source_id="S1", current_text_by_chunk={"CH1": "Revenue grew 12%."}) == ["CH1"]


def test_vector_store_api_upsert_query_delete_and_stats(tmp_path) -> None:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(
        settings=Settings(
            openai_api_key="test-key",
            openai_response_cache_backend="off",
            vector_store_path=str(tmp_path / "vectors.sqlite3"),
        ),
        workflow=workflow,
    )
    client = ApiHarness(app)
    chunks = [
        {
            "tenant_id": "tenant-a",
            "chunk_id": "CH1",
            "source_id": "S1",
            "source_uri": "sec://a",
            "text": "Company A revenue grew 10% in FY2025.",
            "metadata": {"source_type": "sec", "year": 2025},
        },
        {
            "tenant_id": "tenant-b",
            "chunk_id": "CH2",
            "source_id": "S2",
            "source_uri": "sec://b",
            "text": "Company B revenue declined 8% in FY2025.",
            "metadata": {"source_type": "sec", "year": 2025},
        },
    ]

    upsert = client.post("/api/vector-store/upsert", json=chunks)
    query = client.post(
        "/api/vector-store/query",
        json={
            "tenant_id": "tenant-a",
            "query_text": "Company A revenue",
            "metadata_filter": {"source_type": "sec"},
        },
    )
    stale = client.post(
        "/api/vector-store/stale",
        json={"tenant_id": "tenant-a", "source_id": "S1", "current_text_by_chunk": {"CH1": "Company A revenue grew 11%."}},
    )
    stats = client.get("/api/vector-store/stats")
    delete = client.post("/api/vector-store/delete", json={"tenant_id": "tenant-a", "source_id": "S1"})

    assert upsert.status_code == 200
    assert upsert.json()["upserted"] == 2
    assert query.status_code == 200
    assert query.json()["hits"][0]["tenant_id"] == "tenant-a"
    assert query.json()["hits"][0]["source_chunk_id"] == "CH1"
    assert stale.status_code == 200
    assert stale.json()["stale_chunk_ids"] == ["CH1"]
    assert stats.status_code == 200
    assert stats.json()["chunk_count"] == 2
    assert delete.status_code == 200
    assert delete.json()["deleted"] == 1
