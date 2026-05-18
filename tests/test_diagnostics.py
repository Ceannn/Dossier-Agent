import json
from pathlib import Path

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.test_api_smoke import wait_for_status


class FallbackPlanLLM(FakeLLMClient):
    def plan(self, question: str, sources_summary: str):  # type: ignore[override]
        raise RuntimeError("forced planning timeout")


def build_client(llm=None) -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=llm or FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def test_diagnostics_endpoint_returns_llm_trace() -> None:
    client = build_client()
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")

    diagnostics = client.get(f"/api/runs/{run_id}/diagnostics")
    assert diagnostics.status_code == 200
    events = diagnostics.json()
    assert any(event["stage"] == "planning" and event["operation"] == "plan" for event in events)

    summary = client.get(f"/api/runs/{run_id}/diagnostics/summary")
    assert summary.status_code == 200
    summary_payload = summary.json()
    assert summary_payload["completed_calls"] >= 1
    assert summary_payload["health"] in {"healthy", "degraded", "unstable", "unknown"}
    assert "planning:plan" in summary_payload["operation_counts"]


def test_workflow_records_planning_fallback_trace() -> None:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FallbackPlanLLM())
    sources = [
        SourceInput(
            type="text",
            label="Management Update",
            content="Company X reported that revenue grew 15% in 2024 to $460 million and operating margin improved to 18%.",
        )
    ]

    state = workflow.create_run("Should we invest in Company X?", sources)

    assert state.status == "awaiting_review"
    trace_statuses = [(event.stage, event.operation, event.status) for event in state.llm_trace]
    assert ("planning", "plan", "started") in trace_statuses
    assert ("planning", "plan", "fallback") in trace_statuses
