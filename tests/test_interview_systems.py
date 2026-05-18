from __future__ import annotations

from pathlib import Path
import json

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.confidence import build_confidence_budget_report
from dossier_agent.services.failure_injection import run_failure_injection_demo
from dossier_agent.services.flight_recorder import build_flight_recorder_report
from dossier_agent.services.interview import build_interview_packet
from dossier_agent.services.multi_agent_review import build_multi_agent_review_report
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def build_client() -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def load_demo_payload() -> tuple[str, list[SourceInput]]:
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(item) for item in payload["sources"]]


def completed_demo_state():
    question, sources = load_demo_payload()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    state = workflow.create_run(question, sources)
    actions = [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={"resolution": "keep_a", "user_rationale": "Interview demo prefers the primary source."},
        )
        for conflict in state.conflicts
    ]
    return workflow.resume_run(state.run_id, actions=actions, approved=True)


def test_flight_recorder_captures_replay_fingerprint_and_step_hashes() -> None:
    state = completed_demo_state()

    report = build_flight_recorder_report(state)

    assert report.run_id == state.run_id
    assert report.replay_fingerprint
    assert report.source_hash
    assert report.summary["step_count"] >= 7
    assert {step.step_id for step in report.steps} >= {"planning", "evidence", "review", "generation", "export"}
    assert all(step.input_hash and step.output_hash for step in report.steps)
    assert any(step.cited_evidence_ids for step in report.steps if step.step_id == "generation")


def test_confidence_budget_blocks_unreviewed_run_and_scores_completed_run() -> None:
    question, sources = load_demo_payload()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    awaiting_review = workflow.create_run(question, sources)
    blocked = build_confidence_budget_report(awaiting_review)

    assert blocked.decision == "blocked"
    assert any("Unresolved conflicts" in risk for risk in blocked.blocking_risks)

    actions = [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={"resolution": "keep_a", "user_rationale": "Interview demo prefers the primary source."},
        )
        for conflict in awaiting_review.conflicts
    ]
    completed = workflow.resume_run(awaiting_review.run_id, actions=actions, approved=True)
    scored = build_confidence_budget_report(completed)

    assert scored.confidence_score > blocked.confidence_score
    assert scored.summary["citation_issues"] == 0
    assert {component.component_id for component in scored.components} >= {
        "source_coverage",
        "citation_integrity",
        "conflict_resolution",
        "execution_health",
    }


def test_failure_injection_demo_returns_structured_profile_results() -> None:
    report = run_failure_injection_demo(limit=2)

    assert report.total_profiles == 2
    assert report.passed_profiles == 2
    assert all(result.checks for result in report.results)


def test_interview_packet_contains_talk_track_and_acceptance_checks() -> None:
    state = completed_demo_state()
    recorder = build_flight_recorder_report(state)
    budget = build_confidence_budget_report(state)
    failure = run_failure_injection_demo(limit=1)
    multi_agent = build_multi_agent_review_report(state)

    packet = build_interview_packet(
        actor_id="owner-1",
        flight_recorder=recorder,
        confidence_budget=budget,
        failure_injection=failure.model_dump(mode="json"),
        multi_agent_review=multi_agent,
    )

    assert "evidence-governed research workflow" in packet.elevator_pitch
    assert packet.talk_track
    assert packet.architecture_bullets
    assert packet.demo_commands
    assert any("Failure injection passes" in check for check in packet.acceptance_checks)
    assert any("Multi-agent review decision impact" in check for check in packet.acceptance_checks)
    assert "# Dossier Agent Interview Packet" in packet.markdown
    assert "## Acceptance Checks" in packet.markdown
    assert "## Multi-Agent Review Mode" in packet.markdown


def test_multi_agent_review_uses_bounded_roles_and_approved_evidence_only() -> None:
    state = completed_demo_state()

    report = build_multi_agent_review_report(state)

    assert {agent.role for agent in report.agents} == {"bull_case", "bear_case", "audit"}
    approved_ids = set(state.approved_evidence_ids)
    cited_ids = {
        evidence_id
        for agent in report.agents
        for finding in agent.findings
        for evidence_id in finding.evidence_ids
    }
    assert cited_ids <= approved_ids
    assert report.decision_impact in {"blocked", "needs_review", "publish"}
    assert report.confidence_budget.run_id == state.run_id
    assert "bounded pressure-test" in report.summary


def test_multi_agent_review_blocks_unresolved_conflicts() -> None:
    question, sources = load_demo_payload()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    state = workflow.create_run(question, sources)

    report = build_multi_agent_review_report(state)

    assert report.decision_impact == "blocked"
    audit = next(agent for agent in report.agents if agent.role == "audit")
    assert not audit.safe_to_use
    assert any("unresolved conflict" in violation for violation in audit.violations)


def test_interview_endpoints_expose_flight_recorder_confidence_and_failure_harness() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"
    create_resp = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"})
    assert create_resp.status_code == 200
    run_id = create_resp.json()["run_id"]
    client.drain_jobs()

    recorder_resp = client.get(f"/api/runs/{run_id}/flight-recorder")
    confidence_resp = client.get(f"/api/runs/{run_id}/confidence-budget")
    multi_agent_resp = client.post(f"/api/runs/{run_id}/multi-agent-review")
    failure_resp = client.post("/api/failure-injection/demo?limit=1")
    packet_resp = client.post(f"/api/interview/packet?run_id={run_id}", headers={"X-Dossier-Actor": "owner-1"})

    assert recorder_resp.status_code == 200
    assert recorder_resp.json()["summary"]["step_count"] >= 7
    assert confidence_resp.status_code == 200
    assert confidence_resp.json()["decision"] == "blocked"
    assert multi_agent_resp.status_code == 200
    assert {agent["role"] for agent in multi_agent_resp.json()["agents"]} == {"bull_case", "bear_case", "audit"}
    assert multi_agent_resp.json()["decision_impact"] == "blocked"
    assert failure_resp.status_code == 200
    assert failure_resp.json()["passed_profiles"] == 1
    assert packet_resp.status_code == 200
    assert packet_resp.json()["talk_track"]
    assert "Dossier Agent Interview Packet" in packet_resp.json()["markdown"]
