from __future__ import annotations

from fastapi.testclient import TestClient

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import RunState, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.data_sources import DataSourceRegistry, default_data_source_registry
from dossier_agent.services.eval_dashboard import build_run_eval_dashboard_report
from dossier_agent.services.gap_repair import run_gap_repair_round
from dossier_agent.services.research_planner import build_flagship_research_plan
from dossier_agent.workflow import WorkflowService
from tests.fakes import FakeLLMClient


class StaticRepairAdapter:
    adapter_id = "sec_companyfacts"

    def preview(self, config: dict) -> list[SourceInput]:
        return [
            SourceInput(
                type="text",
                label="SEC repair facts",
                content=(
                    "Official SEC companyfacts source. Revenue for the annual period ended 2025 "
                    "was $10.0 billion and net income increased 12%."
                ),
                metadata={"adapter": self.adapter_id, "official_source": True, "cik": config["cik"]},
            )
        ]


def test_research_planner_emits_interview_grade_dimensions() -> None:
    plan = build_flagship_research_plan("Assess ACME risk.")
    assert [item.research_dimension for item in plan] == [
        "business_risk",
        "financial_health",
        "legal_regulatory_risk",
        "macro_exposure",
        "recent_news",
        "data_gaps",
    ]
    assert "sec_companyfacts" in plan[1].tool_hints


def test_tool_registry_exposes_research_tools() -> None:
    specs = default_data_source_registry().tool_specs()
    by_id = {spec.tool_id: spec for spec in specs}
    assert by_id["sec_companyfacts"].official_source is True
    assert "financial_health" in by_id["sec_companyfacts"].default_for_dimensions
    assert by_id["google_news_rss"].output_type == "SourceInput[]"


def test_gap_repair_routes_official_tools_without_network_when_metadata_missing() -> None:
    state = RunState(
        question="Assess ACME risk.",
        sources=[
            SourceInput(
                type="text",
                label="Seed",
                content="ACME faces risk pressure but the financial record is thin.",
                metadata={"cik": "0000000001", "company": "ACME"},
            )
        ],
    )
    state.research_plan = build_flagship_research_plan(state.question)
    state.evidence_items = []
    registry = DataSourceRegistry({"sec_companyfacts": StaticRepairAdapter()})

    new_sources, attempt = run_gap_repair_round(state, registry)

    assert new_sources
    assert attempt.added_source_count == 1
    successful = [item for item in attempt.tool_invocations if item.status == "success"]
    assert successful[0].tool_id == "sec_companyfacts"


def test_workflow_stores_claim_verification_and_eval_dashboard() -> None:
    workflow = WorkflowService(
        repo=InMemoryRunRepository(),
        llm=FakeLLMClient(),
        repair_max_rounds=0,
    )
    state = workflow.create_run(
        "Assess Company X.",
        [
            SourceInput(
                type="text",
                label="Company filing",
                content=(
                    "Company X revenue grew 15% in 2024. Customer concentration risk remains material. "
                    "Operating margin improved to 18%."
                ),
            )
        ],
    )
    actions = [
        {
            "action_type": "resolve_conflict",
            "target_id": conflict.id,
            "detail": {"resolution": "keep_both", "user_rationale": "No material conflict."},
        }
        for conflict in state.conflicts
    ]
    completed = workflow.process_resume_run(state.run_id, actions, approved=True)

    assert completed.claim_verification is not None
    assert completed.claim_verification.total_claims >= 1
    assert completed.eval_dashboard is not None
    assert completed.eval_dashboard.unsupported_claim_count == completed.claim_verification.unsupported_claims


def test_claim_verification_and_dashboard_api_endpoints() -> None:
    workflow = WorkflowService(
        repo=InMemoryRunRepository(),
        llm=FakeLLMClient(),
        repair_max_rounds=0,
    )
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    client = TestClient(app)
    state = workflow.create_run(
        "Assess Company X.",
        [
            SourceInput(
                type="text",
                label="Company filing",
                content="Company X revenue grew 15% in 2024. Customer concentration risk remains material.",
            )
        ],
    )
    workflow.process_resume_run(state.run_id, [], approved=True)

    tools_resp = client.get("/api/tools/registry")
    claim_resp = client.get(f"/api/runs/{state.run_id}/claim-verification")
    dashboard_resp = client.get(f"/api/runs/{state.run_id}/eval-dashboard")

    assert tools_resp.status_code == 200
    assert claim_resp.status_code == 200
    assert claim_resp.json()["total_claims"] >= 1
    assert dashboard_resp.status_code == 200
    assert "replay_fingerprint" in dashboard_resp.json()


def test_tools_preview_endpoint_uses_registry() -> None:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient(), repair_max_rounds=0)
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    client = TestClient(app)

    resp = client.post("/api/tools/preview", json={"adapter": "fred", "api_key": "test"})

    assert resp.status_code == 200
    assert resp.json()[0]["metadata"]["adapter"] == "fred"


def test_claim_verifier_flags_unsupported_claims() -> None:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient(), repair_max_rounds=0)
    state = workflow.initialize_run(
        "Assess unsupported claim.",
        [SourceInput(type="text", label="Seed", content="Revenue grew 15% in 2024.")],
    )
    state.memo_draft = "A phantom operating claim has no mapped evidence [E999]."
    report = build_claim_verification_report(state)
    dashboard = build_run_eval_dashboard_report(state)

    assert report.unsupported_claims == 1
    assert report.blocked is True
    assert dashboard.unsupported_claim_count == 1
