import json
from pathlib import Path

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient
from tests.test_api_smoke import wait_for_status


def build_client() -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def test_section_regeneration_and_compare_latest() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")
    state = client.get(f"/api/runs/{run_id}/state").json()

    client.post(
        f"/api/runs/{run_id}/submit-owner-review",
        json={
            "actions": [
                {
                    "action_type": "resolve_conflict",
                    "target_id": conflict["id"],
                    "detail": {
                        "resolution": "keep_a",
                        "user_rationale": "Prefer the issuer-reported metric for this test.",
                    },
                }
                for conflict in state["conflicts"]
            ],
            "submission_note": "Submit for reviewer approval.",
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    client.post(
        f"/api/runs/{run_id}/reviewer-decision",
        json={"approved": True, "decision_note": "Approved."},
        headers={"X-Dossier-Actor": "reviewer-1"},
    )
    wait_for_status(client, run_id, "completed")

    sections_resp = client.get(f"/api/runs/{run_id}/sections")
    assert sections_resp.status_code == 200
    sections = sections_resp.json()
    assert len(sections) == 5
    assert sections[1]["section_id"] == "SEC2"
    assert sections[1]["generation_mode"] in {"llm", "deterministic_fallback"}

    compare_resp = client.get(f"/api/runs/{run_id}/compare/latest")
    assert compare_resp.status_code == 400

    client.app.state.workflow.llm.generate_section = lambda section_input: (
        "## Reported Performance\n\n"
        "Reported performance remained strong because revenue grew 15% in 2024 to $460 million. [E1]\n\n"
        "Operating leverage also improved because management reported an 18% operating margin. [E2]"
    )

    regenerate_resp = client.post(
        f"/api/runs/{run_id}/sections/SEC2/regenerate",
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert regenerate_resp.status_code == 200
    regenerated = regenerate_resp.json()
    assert regenerated["section_id"] == "SEC2"
    assert regenerated["generation_mode"] == "llm"

    compare_resp = client.get(f"/api/runs/{run_id}/compare/latest")
    assert compare_resp.status_code == 200
    comparison = compare_resp.json()
    assert comparison["changed_section_count"] >= 1
    changed_section = comparison["changed_sections"][0]
    assert changed_section["section_id"] == "SEC2"
    assert changed_section["status"] == "changed"
    assert "Reported performance remained strong" in changed_section["line_diff"]
