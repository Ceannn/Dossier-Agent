import json
from datetime import timedelta
from pathlib import Path
import time

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import ProviderCallRecord, utcnow
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def build_client() -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def test_provider_usage_and_cache_stats_endpoints() -> None:
    client = build_client()
    repo = client.app.state.workflow.repo
    repo.save_provider_call_record(
        ProviderCallRecord(
            run_id=None,
            model="gpt-test",
            stage="planning",
            operation="plan",
            cache_status="miss",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            estimated_cost_usd=0.001,
        )
    )

    usage = client.get("/api/portfolio/provider-usage")
    cache_stats = client.get("/api/provider-cache/stats")
    replay_stats = client.get("/api/provider-replay/stats")

    assert usage.status_code == 200
    assert usage.json()["call_count"] == 1
    assert usage.json()["total_tokens"] == 15
    assert cache_stats.status_code == 200
    assert cache_stats.json()["backend"] == "off"
    assert replay_stats.status_code == 200
    assert replay_stats.json()["backend"] == "off"


def drain_jobs(client: ApiHarness, max_jobs: int | None = None) -> int:
    return client.drain_jobs(max_jobs=max_jobs)


def wait_for_status(client: ApiHarness, run_id: str, expected: str, timeout: float = 2.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        drain_jobs(client)
        resp = client.get(f"/api/runs/{run_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] == expected:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Run {run_id} did not reach status {expected}")


def test_api_smoke_end_to_end() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"
    payload["priority"] = "urgent"
    payload["due_at"] = (utcnow() + timedelta(hours=4)).isoformat()

    create_resp = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"})
    assert create_resp.status_code == 200
    run_id = create_resp.json()["run_id"]

    queued_status = client.get(f"/api/runs/{run_id}")
    assert queued_status.status_code == 200
    assert queued_status.json()["active_job"]["status"] == "pending"
    assert queued_status.json()["active_job"]["job_type"] == "create_run"

    list_resp = client.get("/api/runs")
    assert list_resp.status_code == 200
    assert list_resp.json()[0]["run_id"] == run_id

    status_resp = wait_for_status(client, run_id, "awaiting_review")
    assert status_resp["waiting_for_review"] is True
    assert status_resp["active_job"] is None
    assert status_resp["owner_id"] == "owner-1"
    assert status_resp["reviewer_id"] == "reviewer-1"
    assert status_resp["review_stage"] == "awaiting_owner_review"
    assert status_resp["provider_mode"] == "fake"
    assert status_resp["provider_model"] == "fake-llm"
    assert status_resp["provider_profile"] == "deterministic"
    assert status_resp["priority"] == "urgent"
    assert status_resp["due_at"] is not None
    assert status_resp["overdue"] is False

    queue_resp = client.get("/api/review-queue", headers={"X-Dossier-Actor": "owner-1"})
    assert queue_resp.status_code == 200
    assert queue_resp.json()["needs_my_action"][0]["run_id"] == run_id

    analytics_resp = client.get("/api/review-queue/analytics", headers={"X-Dossier-Actor": "owner-1"})
    assert analytics_resp.status_code == 200
    analytics_payload = analytics_resp.json()
    assert analytics_payload["urgent_runs"] >= 1
    assert analytics_payload["needs_my_action"] >= 1
    assert analytics_payload["bottleneck_stage"] in {
        "awaiting_owner_review",
        "awaiting_reviewer_approval",
        "reviewer_rejected",
        "reviewer_approved",
        "none",
    }

    escalations_resp = client.get("/api/review-queue/escalations", headers={"X-Dossier-Actor": "owner-1"})
    assert escalations_resp.status_code == 200
    assert escalations_resp.json() == []

    notifications_resp = client.get("/api/notifications", headers={"X-Dossier-Actor": "owner-1"})
    assert notifications_resp.status_code == 200
    assert notifications_resp.json() == []

    policy_resp = client.get("/api/ops/policy", headers={"X-Dossier-Actor": "owner-1"})
    assert policy_resp.status_code == 200
    assert len(policy_resp.json()["rules"]) >= 4
    override_resp = client.post(
        "/api/ops/policy/override",
        json={
            "priority": "urgent",
            "owner_wait_hours": 2,
            "reviewer_wait_hours": 3,
            "overdue_critical_hours": 1,
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert override_resp.status_code == 200
    overrides = client.get("/api/ops/policy/overrides", headers={"X-Dossier-Actor": "owner-1"})
    assert overrides.status_code == 200
    assert overrides.json()[0]["priority"] == "urgent"

    review_resp = client.get(f"/api/runs/{run_id}/review")
    assert review_resp.status_code == 200
    review_payload = review_resp.json()
    assert review_payload["run_id"] == run_id
    assert len(review_payload["source_cards"]) == 3
    assert review_payload["source_cards"][0]["conflict_count"] >= 1
    assert review_payload["source_cards"][0]["reliability_label"] in {"primary", "secondary"}
    assert len(review_payload["evidence_lineage"]) == len(state := client.get(f"/api/runs/{run_id}/state").json()["evidence_items"])
    assert len(review_payload["evidence_groups"]) >= 2
    assert {item["research_dimension"] for item in review_payload["research_plan"]} >= {
        "business_risk",
        "financial_health",
        "recent_news",
    }
    assert "keep_a" in review_payload["allowed_conflict_resolutions"]
    assert review_payload["conflict_cards"][0]["item_a"]["id"] == "E1"
    assert review_payload["conflict_cards"][0]["review_recommendation"]["suggested_resolution"] in {
        "keep_a",
        "keep_b",
        "manual_review",
    }

    state_resp = client.get(f"/api/runs/{run_id}/state")
    assert state_resp.status_code == 200
    state = state_resp.json()
    assert len(state["conflicts"]) == 1

    retrieval_resp = client.get(f"/api/runs/{run_id}/retrieval-report")
    assert retrieval_resp.status_code == 200
    retrieval_payload = retrieval_resp.json()
    assert retrieval_payload["chunk_count"] >= retrieval_payload["selected_chunk_count"] >= 1
    assert retrieval_payload["promoted_evidence_ids"]
    assert retrieval_payload["candidates_by_subquestion"]

    graph_resp = client.get(f"/api/runs/{run_id}/graph-trace")
    assert graph_resp.status_code == 200
    graph_nodes = {node["node_id"]: node for node in graph_resp.json()}
    assert {"intake", "planning", "retrieval", "evidence", "conflict", "review"} <= set(graph_nodes)
    assert graph_nodes["retrieval"]["status"] == "completed"

    memory_resp = client.get(f"/api/runs/{run_id}/memory-suggestions")
    assert memory_resp.status_code == 200
    assert isinstance(memory_resp.json(), list)

    evidence_graph_resp = client.get(f"/api/runs/{run_id}/evidence-graph")
    assert evidence_graph_resp.status_code == 200
    evidence_graph = evidence_graph_resp.json()
    assert evidence_graph["summary"]["evidence"] >= 1
    assert evidence_graph["edges"]

    gap_resp = client.get(f"/api/runs/{run_id}/evidence-gaps")
    assert gap_resp.status_code == 200
    assert "total_gaps" in gap_resp.json()

    policy_resp = client.get(f"/api/runs/{run_id}/policy-checks")
    assert policy_resp.status_code == 200
    assert policy_resp.json()["overall_status"] in {"pass", "warn", "fail", "skipped"}

    supervisor_resp = client.post(f"/api/runs/{run_id}/supervisor-dispatch")
    assert supervisor_resp.status_code == 200
    assert supervisor_resp.json()["messages_created"] >= 1
    assert supervisor_resp.json()["completed"] is True

    structured_review_resp = client.post(f"/api/runs/{run_id}/multi-agent-review")
    assert structured_review_resp.status_code == 200
    structured_payload = structured_review_resp.json()
    assert "revision_plan" in structured_payload
    assert "aggregated_verdicts" in structured_payload
    assert "agents" in structured_payload
    detail_resp = client.get(f"/api/runs/{run_id}/multi-agent-review")
    assert detail_resp.status_code == 200
    assert "critiques" in detail_resp.json()

    owner_submit_resp = client.post(
        f"/api/runs/{run_id}/submit-owner-review",
        json={
            "actions": [
                {
                    "action_type": "resolve_conflict",
                    "target_id": conflict["id"],
                    "detail": {
                        "resolution": "keep_a",
                        "user_rationale": "Prefer the issuer-reported metric for this demo.",
                    },
                }
                for conflict in state["conflicts"]
            ],
            "submission_note": "Owner thinks issuer-reported metrics are stronger for the first pass.",
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert owner_submit_resp.status_code == 200
    assert owner_submit_resp.json()["review_stage"] == "awaiting_reviewer_approval"

    reviewer_queue = client.get("/api/review-queue", headers={"X-Dossier-Actor": "reviewer-1"})
    assert reviewer_queue.status_code == 200
    assert reviewer_queue.json()["needs_my_review"][0]["run_id"] == run_id

    reviewer_decision_resp = client.post(
        f"/api/runs/{run_id}/reviewer-decision",
        json={"approved": True, "decision_note": "Looks good, approved for generation."},
        headers={"X-Dossier-Actor": "reviewer-1"},
    )
    assert reviewer_decision_resp.status_code == 200
    assert reviewer_decision_resp.json()["status"] == "processing"
    assert reviewer_decision_resp.json()["active_job"]["job_type"] == "resume_run"

    final_status = wait_for_status(client, run_id, "completed")
    assert final_status["has_final_artifact"] is True
    assert final_status["generation_progress"]["phase"] == "completed"
    assert final_status["review_stage"] == "completed"
    assert (
        final_status["generation_progress"]["completed_sections"]
        == final_status["generation_progress"]["total_sections"]
    )

    debate_resp = client.post(f"/api/runs/{run_id}/multi-agent-debate")
    assert debate_resp.status_code == 200
    debate_payload = debate_resp.json()
    assert debate_payload["claims_reviewed"] >= 1
    assert debate_payload["rounds"] >= 1
    assert debate_payload["trace_path"].endswith("/multi_agent_debate.json")
    debate_detail_resp = client.get(f"/api/runs/{run_id}/multi-agent-debate")
    assert debate_detail_resp.status_code == 200
    assert "verdicts" in debate_detail_resp.json()

    export_resp = client.get(f"/api/runs/{run_id}/export")
    assert export_resp.status_code == 200
    assert "Decision Memo" in export_resp.json()["markdown"]

    eval_resp = client.post(f"/api/runs/{run_id}/eval/alignment", headers={"X-Dossier-Actor": "owner-1"})
    assert eval_resp.status_code == 200
    eval_payload = eval_resp.json()
    assert eval_payload["run_id"] == run_id
    assert eval_payload["eval"]["total_checked"] >= 1

    eval_list_resp = client.get(f"/api/runs/{run_id}/evals")
    assert eval_list_resp.status_code == 200
    assert eval_list_resp.json()[0]["eval_type"] == "p1_alignment"

    reliability_resp = client.post(f"/api/runs/{run_id}/eval/reliability", headers={"X-Dossier-Actor": "owner-1"})
    assert reliability_resp.status_code == 200
    assert reliability_resp.json()["eval"]["total_sources"] >= 1

    temporal_resp = client.post(f"/api/runs/{run_id}/eval/temporal", headers={"X-Dossier-Actor": "owner-1"})
    assert temporal_resp.status_code == 200
    assert temporal_resp.json()["eval"]["total_checked"] >= 1

    support_resp = client.get(f"/api/runs/{run_id}/support-matrix")
    assert support_resp.status_code == 200
    support_payload = support_resp.json()
    assert support_payload["total_claims"] >= 1
    assert support_payload["avg_support_score"] >= 0

    support_eval_resp = client.post(f"/api/runs/{run_id}/eval/support-matrix", headers={"X-Dossier-Actor": "owner-1"})
    assert support_eval_resp.status_code == 200
    assert support_eval_resp.json()["matrix"]["total_claims"] == support_payload["total_claims"]

    eval_types = {record["eval_type"] for record in client.get(f"/api/runs/{run_id}/evals").json()}
    assert {"p1_alignment", "p1_source_reliability", "p1_temporal_consistency", "p1_support_matrix"} <= eval_types

    portfolio_resp = client.get("/api/portfolio/dashboard", headers={"X-Dossier-Actor": "owner-1"})
    assert portfolio_resp.status_code == 200
    portfolio_payload = portfolio_resp.json()
    assert portfolio_payload["completed_runs"] >= 1
    assert portfolio_payload["completion_rate"] > 0
    assert portfolio_payload["eval_coverage_rate"] > 0
    assert portfolio_payload["fully_audited_run_count"] >= 1

    scorecards_resp = client.get("/api/portfolio/scorecards", headers={"X-Dossier-Actor": "owner-1"})
    assert scorecards_resp.status_code == 200
    assert any(item["actor_id"] == "owner-1" for item in scorecards_resp.json())

    exemplar_resp = client.get("/api/portfolio/exemplars", headers={"X-Dossier-Actor": "owner-1"})
    assert exemplar_resp.status_code == 200
    exemplar_ids = {item["run_id"] for item in exemplar_resp.json()}
    assert run_id in exemplar_ids

    health_resp = client.get("/api/portfolio/health", headers={"X-Dossier-Actor": "owner-1"})
    assert health_resp.status_code == 200
    health_payload = health_resp.json()
    assert health_payload["fully_audited_runs"] >= 1
    assert health_payload["audit_coverage_rate"] > 0
    assert isinstance(health_payload["top_risks"], list)

    benchmark_resp = client.get("/api/portfolio/provider-benchmark", headers={"X-Dossier-Actor": "owner-1"})
    assert benchmark_resp.status_code == 200
    benchmark_rows = benchmark_resp.json()
    assert benchmark_rows[0]["provider_mode"] == "fake"
    assert benchmark_rows[0]["provider_profile"] == "deterministic"
    assert benchmark_rows[0]["run_count"] >= 1

    benchmark_export_resp = client.post("/api/portfolio/provider-benchmark/export", headers={"X-Dossier-Actor": "owner-1"})
    assert benchmark_export_resp.status_code == 200
    assert "Provider Benchmark Snapshot" in benchmark_export_resp.json()["title"]

    benchmark_history_resp = client.get("/api/portfolio/provider-benchmark/history", headers={"X-Dossier-Actor": "owner-1"})
    assert benchmark_history_resp.status_code == 200
    assert len(benchmark_history_resp.json()) >= 1

    benchmark_narrative_resp = client.get(
        "/api/portfolio/provider-benchmark/narrative/latest",
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert benchmark_narrative_resp.status_code == 200
    assert benchmark_narrative_resp.json()["headline"]

    digest_generate_resp = client.post("/api/portfolio/digests/generate", headers={"X-Dossier-Actor": "owner-1"})
    assert digest_generate_resp.status_code == 200
    assert "Portfolio Digest" in digest_generate_resp.json()["title"]

    digest_list_resp = client.get("/api/portfolio/digests", headers={"X-Dossier-Actor": "owner-1"})
    assert digest_list_resp.status_code == 200
    assert len(digest_list_resp.json()) >= 1

    trend_resp = client.get("/api/portfolio/trends/export", headers={"X-Dossier-Actor": "owner-1"})
    assert trend_resp.status_code == 200
    assert "completion_rate" in trend_resp.json()["csv"]

    ops_cycle_resp = client.post("/api/ops/run-cycle", headers={"X-Dossier-Actor": "owner-1"})
    assert ops_cycle_resp.status_code == 200
    assert ops_cycle_resp.json()["actor_count"] == 1

    ops_history = client.get("/api/ops/history", headers={"X-Dossier-Actor": "owner-1"})
    assert ops_history.status_code == 200
    assert len(ops_history.json()) >= 1
    assert ops_history.json()[0]["scope"] == "single_actor"

    timeline_resp = client.get(f"/api/runs/{run_id}/timeline")
    assert timeline_resp.status_code == 200
    timeline_types = [event["event_type"] for event in timeline_resp.json()]
    assert "run_created" in timeline_types
    assert "owner_review_requested" in timeline_types
    assert "owner_review_submitted" in timeline_types
    assert "reviewer_approved" in timeline_types
    assert "artifact_completed" in timeline_types

    lifecycle_resp = client.get(f"/api/runs/{run_id}/lifecycle-summary")
    assert lifecycle_resp.status_code == 200
    lifecycle_payload = lifecycle_resp.json()
    assert lifecycle_payload["priority"] == "urgent"
    assert lifecycle_payload["owner_review_rounds"] == 1
    assert lifecycle_payload["current_blocker"] == "none"

    prompt_eval_resp = client.post("/api/evals/prompt-suite", headers={"X-Dossier-Actor": "owner-1"})
    assert prompt_eval_resp.status_code == 200
    prompt_payload = prompt_eval_resp.json()
    assert {item["prompt_name"] for item in prompt_payload["summaries"]} == {
        "planner",
        "structure_extraction",
        "conflict_judge",
        "section_writer",
    }

    prompt_history_resp = client.get("/api/evals/prompt-suite/history", headers={"X-Dossier-Actor": "owner-1"})
    assert prompt_history_resp.status_code == 200
    assert len(prompt_history_resp.json()) >= 1

    bundle_resp = client.post("/api/interview/demo-bundle/export", headers={"X-Dossier-Actor": "owner-1"})
    assert bundle_resp.status_code == 200
    assert "This is not a RAG chatbot" in bundle_resp.json()["markdown"]
    assert bundle_resp.json()["artifacts"]["run_id"] == run_id

    bundle_history_resp = client.get("/api/interview/demo-bundle/history", headers={"X-Dossier-Actor": "owner-1"})
    assert bundle_history_resp.status_code == 200
    assert len(bundle_history_resp.json()) >= 1


def test_resume_requires_conflict_rationale() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    create_resp = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"})
    run_id = create_resp.json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")
    state = client.get(f"/api/runs/{run_id}/state").json()

    owner_submit_resp = client.post(
        f"/api/runs/{run_id}/submit-owner-review",
        json={
            "actions": [
                {
                    "action_type": "resolve_conflict",
                    "target_id": state["conflicts"][0]["id"],
                    "detail": {"resolution": "keep_a"},
                }
            ]
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert owner_submit_resp.status_code == 400
    assert "user_rationale" in owner_submit_resp.json()["detail"]


def test_owner_submission_requires_all_conflicts_resolved() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    create_resp = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"})
    run_id = create_resp.json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")

    owner_submit_resp = client.post(
        f"/api/runs/{run_id}/submit-owner-review",
        json={"actions": [], "submission_note": "Submitting without resolving conflicts."},
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert owner_submit_resp.status_code == 400
    assert "resolve all conflicts" in owner_submit_resp.json()["detail"]


def test_reviewer_reject_returns_run_to_owner_queue() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")
    state = client.get(f"/api/runs/{run_id}/state").json()

    submit_resp = client.post(
        f"/api/runs/{run_id}/submit-owner-review",
        json={
            "actions": [
                {
                    "action_type": "resolve_conflict",
                    "target_id": conflict["id"],
                    "detail": {
                        "resolution": "keep_a",
                        "user_rationale": "Owner sends first-pass resolution.",
                    },
                }
                for conflict in state["conflicts"]
            ],
            "submission_note": "Please review this first pass.",
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert submit_resp.status_code == 200

    reject_resp = client.post(
        f"/api/runs/{run_id}/reviewer-decision",
        json={"approved": False, "decision_note": "Need a stronger rationale on the retained claim."},
        headers={"X-Dossier-Actor": "reviewer-1"},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["review_stage"] == "reviewer_rejected"

    owner_queue = client.get("/api/review-queue", headers={"X-Dossier-Actor": "owner-1"})
    assert owner_queue.status_code == 200
    assert owner_queue.json()["returned_to_me"][0]["run_id"] == run_id

    timeline = client.get(f"/api/runs/{run_id}/timeline").json()
    assert any(event["event_type"] == "reviewer_rejected" for event in timeline)

    lifecycle = client.get(f"/api/runs/{run_id}/lifecycle-summary").json()
    assert lifecycle["return_count"] == 1
    assert lifecycle["current_blocker"] == "owner"


def test_queue_analytics_marks_overdue_runs() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"
    payload["priority"] = "high"
    payload["due_at"] = (utcnow() - timedelta(hours=1)).isoformat()

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")

    queue = client.get("/api/review-queue", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert queue["needs_my_action"][0]["overdue"] is True

    analytics = client.get("/api/review-queue/analytics", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert analytics["overdue_runs"] >= 1

    escalations = client.get("/api/review-queue/escalations", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert escalations
    assert escalations[0]["run_id"] == run_id
    assert escalations[0]["target"] == "owner"


def test_policy_override_changes_escalation_threshold() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"
    payload["priority"] = "urgent"

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")

    before = client.get("/api/review-queue/escalations", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert before == []

    client.post(
        "/api/ops/policy/override",
        json={
            "priority": "urgent",
            "owner_wait_hours": 0.0,
            "reviewer_wait_hours": 0.0,
            "overdue_critical_hours": 999.0,
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    after = client.get("/api/review-queue/escalations", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert after
    assert after[0]["run_id"] == run_id

    send_resp = client.post("/api/review-queue/notifications/send", headers={"X-Dossier-Actor": "owner-1"})
    assert send_resp.status_code == 200
    payload = send_resp.json()
    assert payload["sent_count"] >= 1

    notifications = client.get("/api/notifications", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert notifications
    assert notifications[0]["status"] == "pending"

    ack_resp = client.post(
        f"/api/notifications/{notifications[0]['notification_id']}/acknowledge",
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert ack_resp.status_code == 200
    assert ack_resp.json()["status"] == "acknowledged"

    ops_cycle = client.post("/api/ops/run-cycle", headers={"X-Dossier-Actor": "owner-1"}).json()
    assert ops_cycle["total_notifications"] >= 0
    assert ops_cycle["digests_created"] >= 1
    assert ops_cycle["benchmarks_exported"] >= 1

    team_cycle = client.post("/api/ops/run-cycle/all").json()
    assert team_cycle["scope"] == "all_actors"
    assert team_cycle["actor_count"] >= 1


def test_portfolio_exemplar_surfaces_attention_needed_run() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"
    payload["priority"] = "urgent"
    payload["due_at"] = (utcnow() - timedelta(hours=2)).isoformat()

    run_id = client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"}).json()["run_id"]
    wait_for_status(client, run_id, "awaiting_review")

    exemplar_resp = client.get("/api/portfolio/exemplars", headers={"X-Dossier-Actor": "owner-1"})
    assert exemplar_resp.status_code == 200
    exemplars = exemplar_resp.json()
    matching = [item for item in exemplars if item["run_id"] == run_id]
    assert matching
    assert matching[0]["label"] == "attention_needed"


def test_team_ops_cycle_covers_multiple_actors() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))

    first = dict(payload)
    first["reviewer_id"] = "reviewer-1"
    client.post("/api/runs", json=first, headers={"X-Dossier-Actor": "owner-1"})

    second = dict(payload)
    second["reviewer_id"] = "reviewer-2"
    client.post("/api/runs", json=second, headers={"X-Dossier-Actor": "owner-2"})

    drain_jobs(client)
    drain_jobs(client)

    team_cycle = client.post("/api/ops/run-cycle/all")
    assert team_cycle.status_code == 200
    payload = team_cycle.json()
    assert payload["scope"] == "all_actors"
    assert payload["actor_count"] >= 4
    actor_ids = {item["actor_id"] for item in payload["results"]}
    assert {"owner-1", "owner-2", "reviewer-1", "reviewer-2"} <= actor_ids


def test_digest_diff_and_ops_anomalies_surface_regressions() -> None:
    client = build_client()
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    payload["reviewer_id"] = "reviewer-1"

    client.post("/api/runs", json=payload, headers={"X-Dossier-Actor": "owner-1"})
    drain_jobs(client)
    client.post("/api/portfolio/digests/generate", headers={"X-Dossier-Actor": "owner-1"})
    client.post("/api/portfolio/provider-benchmark/export", headers={"X-Dossier-Actor": "owner-1"})

    overdue_payload = dict(payload)
    overdue_payload["due_at"] = (utcnow() - timedelta(hours=3)).isoformat()
    client.post("/api/runs", json=overdue_payload, headers={"X-Dossier-Actor": "owner-1"})
    drain_jobs(client)
    client.post("/api/review-queue/notifications/send", headers={"X-Dossier-Actor": "owner-1"})
    client.post("/api/portfolio/digests/generate", headers={"X-Dossier-Actor": "owner-1"})
    client.post("/api/portfolio/provider-benchmark/export", headers={"X-Dossier-Actor": "owner-1"})

    digest_diff = client.get("/api/portfolio/digests/compare/latest", headers={"X-Dossier-Actor": "owner-1"})
    assert digest_diff.status_code == 200
    metrics = {item["metric"]: item for item in digest_diff.json()["metrics"]}
    assert metrics["open_runs"]["delta"] >= 1
    assert metrics["overdue_open_runs"]["delta"] >= 1

    benchmark_diff = client.get("/api/portfolio/provider-benchmark/compare/latest", headers={"X-Dossier-Actor": "owner-1"})
    assert benchmark_diff.status_code == 200
    assert benchmark_diff.json()["rows"]

    anomalies = client.get("/api/ops/anomalies/latest", headers={"X-Dossier-Actor": "owner-1"})
    assert anomalies.status_code == 200
    assert any(item["metric"] == "overdue_open_runs" for item in anomalies.json())

    weekly = client.get("/api/ops/reports/weekly", headers={"X-Dossier-Actor": "owner-1"})
    assert weekly.status_code == 200
    assert "Weekly Ops Report" in weekly.json()["markdown"]

    weekly_export = client.post("/api/ops/reports/weekly/export", headers={"X-Dossier-Actor": "owner-1"})
    assert weekly_export.status_code == 200
    assert "Weekly Ops Report" in weekly_export.json()["title"]

    weekly_history = client.get("/api/ops/reports/weekly/history", headers={"X-Dossier-Actor": "owner-1"})
    assert weekly_history.status_code == 200
    assert len(weekly_history.json()) >= 1

    client.post("/api/ops/run-cycle", headers={"X-Dossier-Actor": "owner-1"})
    anomaly_log = client.get("/api/ops/anomalies", headers={"X-Dossier-Actor": "owner-1"})
    assert anomaly_log.status_code == 200
    assert anomaly_log.json()
    pending = anomaly_log.json()[0]
    ack = client.post(f"/api/ops/anomalies/{pending['anomaly_id']}/acknowledge", headers={"X-Dossier-Actor": "owner-1"})
    assert ack.status_code == 200
    assert ack.json()["status"] == "acknowledged"
    resolved = client.post(
        f"/api/ops/anomalies/{pending['anomaly_id']}/resolve",
        json={"resolution_note": "Raised threshold temporarily during provider migration."},
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert resolved.json()["resolution_note"] == "Raised threshold temporarily during provider migration."
