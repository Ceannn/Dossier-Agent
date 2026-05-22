from __future__ import annotations

from dossier_agent.services.vector_store_demo import SQLiteVectorStoreDemo, run_vector_db_demo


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
    store = SQLiteVectorStoreDemo(str(tmp_path / "vectors.sqlite3"))
    store.upsert_chunk(
        tenant_id="tenant-a",
        chunk_id="CH1",
        source_id="S1",
        source_uri="sec://a",
        text="Revenue grew 10%.",
        metadata={"source_type": "sec"},
    )

    assert store.stale_chunks(tenant_id="tenant-a", source_id="S1", current_text_by_chunk={"CH1": "Revenue grew 10%."}) == []
    assert store.stale_chunks(tenant_id="tenant-a", source_id="S1", current_text_by_chunk={"CH1": "Revenue grew 12%."}) == ["CH1"]
