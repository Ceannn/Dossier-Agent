from __future__ import annotations

from pathlib import Path

from dossier_agent.models import DagNode, DagPlan, RagRetrievalConfig, RunState, SourceInput
from dossier_agent.services.dag_executor import MinimalDagExecutor
from dossier_agent.services.dag_planner import build_dag_plan
from dossier_agent.services import rag_ablation
from dossier_agent.services.rag_ablation import run_ablation, run_hypersearch
from dossier_agent.services.rag_eval import build_fixture_chunks, load_eval_queries, mean_reciprocal_rank, recall_at_k
from dossier_agent.services.rag_retrieval import retrieve
from dossier_agent.services.reranker import rerank
from dossier_agent.services.semantic_router import route_query
from dossier_agent.services.structural_chunking import structural_chunk_sources
from dossier_agent.services.context_packer import pack_approved_evidence_by_section
from dossier_agent.services.data_sources import DataSourceRegistry
from dossier_agent.services.tool_execution import execute_tool_with_validation
from dossier_agent.models import ToolExecutionInput, MemoOutline, OutlineSection, EvidenceItem, SourceRef


def test_semantic_router_maps_finance_risk_news_and_mixed() -> None:
    financial = route_query("What was AAPL revenue and net income in 2024?")
    risk = route_query("Show Item 1A 10-K risk factors for AAPL.")
    news = route_query("Recent news headline sentiment for TSLA.")
    mixed = route_query("Need revenue, risk factors, recent news, and inflation macro context.")

    assert financial.intent == "financial_facts"
    assert financial.suggested_tools == ["sec_companyfacts"]
    assert risk.intent == "risk_factors"
    assert risk.suggested_tools == ["sec_10k_risk"]
    assert news.intent == "news_sentiment"
    assert news.suggested_tools == ["google_news_rss"]
    assert mixed.intent == "mixed_due_diligence"
    assert {"sec_companyfacts", "sec_10k_risk", "google_news_rss", "bls", "world_bank"} <= set(mixed.suggested_tools)


def test_dag_plan_contains_expected_nodes_and_dependencies() -> None:
    plan = build_dag_plan("AAPL revenue and risk factors")
    by_type = {node.node_type: node for node in plan.nodes}

    assert "tool_call" in by_type
    assert by_type["chunk"].depends_on
    assert by_type["retrieve"].depends_on == ["chunk_01"]
    assert by_type["rerank"].depends_on == ["retrieve_01"]
    assert by_type["detect_conflicts"].depends_on == ["extract_01"]
    assert by_type["detect_gaps"].depends_on == ["conflict_01"]
    assert by_type["repair_loop"].depends_on == ["gap_01"]
    assert by_type["context_pack"].depends_on == ["repair_01"]
    assert by_type["integrity_gate"].depends_on == ["verify_01"]


def test_dag_executor_logs_hashes_resume_and_failures(tmp_path: Path) -> None:
    state = RunState(
        question="AAPL revenue and risk factors",
        sources=[
            SourceInput(
                type="text",
                label="AAPL fixture",
                content="AAPL revenue was $391 billion in 2024.\n\nItem 1A Risk Factors. AAPL faces supply chain risk.",
                metadata={"ticker": "AAPL", "adapter": "sec_10k_risk", "official_source": True},
            )
        ],
    )
    executor = MinimalDagExecutor(report_dir=tmp_path, allow_tool_fallback=True)
    result = executor.execute(state)

    assert result.status == "completed"
    assert all(log.input_hash for log in result.step_logs)
    assert all(log.output_hash for log in result.step_logs if log.status == "completed")
    assert state.dag_plan is not None
    assert state.dag_step_logs
    assert "packed_context" in state.runtime_artifacts
    assert (tmp_path / state.run_id / "steps.jsonl").exists()

    resumed = executor.execute(state, plan=result.plan, resume_step_logs=result.step_logs)
    assert resumed.step_logs[0].status == "skipped"
    assert resumed.step_logs[0].metadata["resume_skip"] is True

    failing_plan = DagPlan(
        run_id=state.run_id,
        query=state.question,
        router_output=route_query(state.question),
        nodes=[
            DagNode(node_id="tool_bad", node_type="tool_call", name="Bad tool", tool_id="missing_tool"),
            DagNode(node_id="chunk_01", node_type="chunk", name="Chunk", depends_on=["tool_bad"]),
        ],
    )
    strict = MinimalDagExecutor(report_dir=tmp_path, allow_tool_fallback=False)
    failed = strict.execute(state, plan=failing_plan)

    assert failed.status == "failed"
    assert failed.step_logs[0].status == "failed"
    assert failed.step_logs[0].error


class EmptyNewsAdapter:
    adapter_id = "google_news_rss"

    def preview(self, config: dict) -> list[SourceInput]:
        if config.get("repair_reason"):
            return [
                SourceInput(
                    type="text",
                    label="Repaired news",
                    content="Recent news headlines for AAPL show mixed sentiment.",
                    metadata={"adapter": self.adapter_id, "published_at": "2026-01-01"},
                )
            ]
        return []


def test_schema_validated_tool_execution_repairs_empty_result() -> None:
    result = execute_tool_with_validation(
        DataSourceRegistry({"google_news_rss": EmptyNewsAdapter()}),
        ToolExecutionInput(tool_id="google_news_rss", config={}, query="AAPL recent news sentiment"),
    )

    assert result.status == "success"
    assert result.repaired is True
    assert result.repair_strategy == "rewrite_news_query"
    assert result.sources[0].metadata["validated_schema"] is True


def test_structural_chunking_sec_sections_and_parent_child_table() -> None:
    source = SourceInput(
        type="text",
        label="AAPL 10-K",
        content=(
            "Item 1A. Risk Factors\n\nAAPL faces supply chain risks.\n\n"
            "| Metric | FY2024 | FY2023 |\n|---|---:|---:|\n| Revenue | $391 billion | $383 billion |\n| Net income | $93 billion | $97 billion |"
        ),
        metadata={"adapter": "sec_10k_risk", "ticker": "AAPL", "official_source": True},
    )
    chunks = structural_chunk_sources([source])
    item_1a = [chunk for chunk in chunks if chunk.section == "Item 1A"]
    table_parent = next(chunk for chunk in chunks if chunk.chunk_type == "table_parent")
    table_summary = next(chunk for chunk in chunks if chunk.chunk_type == "table_summary")

    assert item_1a
    assert table_summary.parent_id == table_parent.chunk_id
    assert "Revenue" in table_parent.text and "Net income" in table_parent.text

    result = retrieve(
        "AAPL FY2024 revenue financial table",
        chunks,
        RagRetrievalConfig(mode="hybrid", top_k=3, use_parent_child=True),
    )
    assert any(hit.parent_text and "Revenue" in hit.parent_text for hit in result.hits)


def test_hybrid_retrieval_and_reranker_finance_metadata() -> None:
    chunks = build_fixture_chunks()
    bm25 = retrieve("AAPL 2024 revenue", chunks, RagRetrievalConfig(mode="bm25", top_k=5))
    dense = retrieve("semantic supply chain risks for Apple operations", chunks, RagRetrievalConfig(mode="dense", top_k=5))
    hybrid = retrieve("AAPL 2024 revenue official source", chunks, RagRetrievalConfig(mode="hybrid", top_k=5, ticker_match_weight=0.2))

    assert "aapl_sec_facts_2024_revenue" in [hit.chunk_id for hit in bm25.hits]
    assert "aapl_10k_item1a_supply_chain" in [hit.chunk_id for hit in dense.hits]
    assert hybrid.hits[0].ticker_match_score == 1.0

    low_ticker = retrieve("MSFT 2024 revenue official source", chunks, RagRetrievalConfig(mode="hybrid", top_k=5, ticker_match_weight=0.2))
    assert hybrid.hits[0].chunk_id != low_ticker.hits[0].chunk_id or hybrid.hits[0].ticker_match_score > low_ticker.hits[0].ticker_match_score

    reranked = rerank("AAPL 2024 revenue", hybrid.hits, top_k=5)
    assert reranked[0].source_trust_score >= 1.0
    assert "official source" in reranked[0].rerank_reason

    wrong_period = retrieve("AAPL 2024 revenue", chunks, RagRetrievalConfig(mode="hybrid", top_k=10))
    ranked = rerank("AAPL 2024 revenue", wrong_period.hits, top_k=10)
    old_hit = next(hit for hit in ranked if hit.chunk_id == "aapl_web_wrong_period_2021_revenue")
    official_hit = next(hit for hit in ranked if hit.chunk_id == "aapl_sec_facts_2024_revenue")
    assert official_hit.score > old_hit.score
    assert len({hit.source_uri for hit in ranked[:5]}) >= 2


def test_rag_eval_ablation_and_hypersearch_outputs(tmp_path: Path, monkeypatch) -> None:
    queries = load_eval_queries("data/eval/finance_rag_eval.yaml")
    chunks = build_fixture_chunks()
    report_path = tmp_path / "ablation_report.md"
    dashboard_path = tmp_path / "eval_dashboard.json"
    csv_path = tmp_path / "hypersearch_results.csv"

    assert len(queries) >= 30
    assert recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert mean_reciprocal_rank(["x", "b"], ["b"]) == 0.5

    rows = run_ablation(queries, chunks, report_path=report_path, dashboard_path=dashboard_path)
    monkeypatch.setattr(
        rag_ablation,
        "product",
        lambda *iterables: __import__("itertools").islice(__import__("itertools").product(*iterables), 3),
    )
    search_rows = run_hypersearch(queries, chunks, csv_path=csv_path)

    assert report_path.exists()
    assert dashboard_path.exists()
    assert csv_path.exists()
    assert len(rows) == 6
    assert search_rows
    assert {"chunk_size", "overlap", "freshness_weight", "period_match_weight"} <= set(search_rows[0])


def test_context_packer_uses_only_approved_evidence_and_preserves_ids() -> None:
    state = RunState(
        question="Pack context",
        sources=[SourceInput(type="text", label="Seed", content="Seed source")],
    )
    state.evidence_items = [
        EvidenceItem(
            id="E1",
            claim="AAPL revenue was $391 billion in 2024.",
            verbatim="Official SEC source says AAPL revenue was $391 billion in 2024.",
            source=SourceRef(type="text", uri="sec://aapl/companyfacts"),
            sub_question_id="SEC1",
            raw_extraction_id="RX1",
            confidence=0.9,
            review_status="approved",
            metadata={"official_source": True},
        ),
        EvidenceItem(
            id="E2",
            claim="Unapproved claim.",
            verbatim="Unapproved quote.",
            source=SourceRef(type="text", uri="web://aapl/blog"),
            sub_question_id="SEC1",
            raw_extraction_id="RX2",
            confidence=0.9,
        ),
    ]
    state.approved_evidence_ids = ["E1"]
    state.outline = MemoOutline(sections=[OutlineSection(id="SEC1", title="Summary", description="", relevant_evidence_ids=["E1", "E2"], order=1)])

    packed = pack_approved_evidence_by_section(state)

    assert packed["SEC1"][0]["evidence_id"] == "E1"
    assert all(item["evidence_id"] != "E2" for item in packed["SEC1"])
