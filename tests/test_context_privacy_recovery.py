from __future__ import annotations

from datetime import timedelta

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import RunJob, SourceInput, utcnow
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.context_compression import build_context_compression_report
from dossier_agent.services.privacy_guard import build_privacy_guard_report, redact_text
from dossier_agent.worker import RunWorker
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def _workflow() -> WorkflowService:
    return WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())


def test_context_compression_report_tracks_stage_ratios() -> None:
    workflow = _workflow()
    state = workflow.create_run(
        "Should we approve Company A?",
        [
            SourceInput(
                type="text",
                label="Source A",
                content=(
                    "Company A revenue grew 10% in 2025. " * 20
                    + "Customer concentration remains a risk."
                ),
            )
        ],
    )

    report = build_context_compression_report(state)

    assert report.raw_chars > 0
    assert report.final_prompt_chars > 0
    assert 0 < report.compression_ratio_raw_to_prompt <= 1
    assert {stage.stage for stage in report.stages} >= {"raw_sources", "evidence_items", "section_prompt_pack"}


def test_privacy_guard_detects_and_redacts_secrets() -> None:
    workflow = _workflow()
    state = workflow.create_run(
        "Check privacy",
        [
            SourceInput(
                type="text",
                label="Sensitive source",
                content="Contact analyst@example.com. Secret key token_1234567890abcdef1234567890abcdef should not persist.",
            )
        ],
    )

    report = build_privacy_guard_report(state)

    assert not report.safe_for_provider
    assert report.critical_findings >= 1
    assert any(finding.finding_type == "email" for finding in report.findings)
    assert "analyst@example.com" not in redact_text("analyst@example.com")


def test_queue_reclaimer_requeues_stale_running_job_and_fails_exhausted_job() -> None:
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    old = utcnow() - timedelta(hours=2)
    state_a = workflow.initialize_run("A", [SourceInput(type="text", content="Company A revenue grew 10% in 2025.")])
    state_b = workflow.initialize_run("B", [SourceInput(type="text", content="Company B revenue grew 10% in 2025.")])
    retry_job = repo.enqueue_job(RunJob(run_id=state_a.run_id, job_type="create_run", status="running", claimed_at=old, attempt_count=1))
    exhausted_job = repo.enqueue_job(RunJob(run_id=state_b.run_id, job_type="create_run", status="running", claimed_at=old, attempt_count=3))

    report = repo.reclaim_stale_jobs(lease_timeout_seconds=60, max_attempts=3)

    assert report.reclaimed_jobs == 1
    assert report.failed_jobs == 1
    assert repo.get_job(retry_job.job_id).status == "pending"
    assert repo.get_job(exhausted_job.job_id).status == "failed"


def test_worker_reclaims_stale_jobs_before_claiming_next() -> None:
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    state = workflow.initialize_run("A", [SourceInput(type="text", content="Company A revenue grew 10% in 2025.")])
    old = utcnow() - timedelta(hours=2)
    job = repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run", status="running", claimed_at=old, attempt_count=1))
    worker = RunWorker(repo=repo, workflow=workflow, lease_timeout_seconds=60, max_attempts=3)

    processed = worker.run_until_idle(max_jobs=1)

    assert processed == 1
    assert repo.get_job(job.job_id).status == "completed"


def test_context_privacy_and_reclaimer_endpoints() -> None:
    workflow = _workflow()
    app = create_app(
        settings=Settings(
            openai_api_key="test-key",
            openai_response_cache_backend="off",
            queue_lease_timeout_seconds=60,
            queue_max_attempts=3,
        ),
        workflow=workflow,
    )
    client = ApiHarness(app)
    create_resp = client.post(
        "/api/runs",
        json={
            "question": "Check Company C",
            "reviewer_id": "reviewer-1",
            "sources": [
                {
                    "type": "text",
                    "label": "Sensitive filing",
                    "content": "Company C revenue grew 5% in 2025. Contact owner@example.com.",
                }
            ],
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert create_resp.status_code == 200
    run_id = create_resp.json()["run_id"]
    client.drain_jobs()

    compression = client.get(f"/api/runs/{run_id}/context-compression")
    privacy = client.get(f"/api/runs/{run_id}/privacy-guard")
    reclaim = client.post("/api/queue/reclaim-stale")

    assert compression.status_code == 200
    assert compression.json()["raw_chars"] > 0
    assert privacy.status_code == 200
    assert privacy.json()["finding_count"] >= 1
    assert reclaim.status_code == 200
    assert reclaim.json()["lease_timeout_seconds"] == 60
