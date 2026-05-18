import json
from pathlib import Path

import pytest

from dossier_agent.models import CitationIssue, ReviewAction, RunJob, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.worker import RunWorker
from dossier_agent.workflow import WorkflowService

from tests.fakes import FakeLLMClient


def load_demo_sources() -> tuple[str, list[SourceInput]]:
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(source) for source in payload["sources"]]


def test_worker_processes_create_and_resume_jobs() -> None:
    question, sources = load_demo_sources()
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    worker = RunWorker(repo=repo, workflow=workflow)

    state = workflow.initialize_run(question, sources)
    create_job = repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run"))

    processed = worker.run_until_idle()

    assert processed == 1
    assert repo.get_job(create_job.job_id).status == "completed"

    updated = workflow.get_run(state.run_id)
    assert updated.status == "awaiting_review"
    assert updated.conflicts

    resume_job = repo.enqueue_job(
        RunJob(
            run_id=state.run_id,
            job_type="resume_run",
            payload={
                "approved": True,
                "actions": [
                    ReviewAction(
                        action_type="resolve_conflict",
                        target_id=updated.conflicts[0].id,
                        detail={
                            "resolution": "keep_a",
                            "user_rationale": "Prefer issuer-reported data for this test.",
                        },
                    ).model_dump(mode="json")
                ],
            },
        )
    )

    processed = worker.run_until_idle()

    assert processed == 1
    assert repo.get_job(resume_job.job_id).status == "completed"
    assert workflow.get_run(state.run_id).status == "completed"


def test_worker_marks_run_failed_when_citation_issues_remain(monkeypatch: pytest.MonkeyPatch) -> None:
    question, sources = load_demo_sources()
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    worker = RunWorker(repo=repo, workflow=workflow)

    state = workflow.create_run(question, sources)

    def fake_finalize_memo_markdown(*args, **kwargs):  # type: ignore[no-untyped-def]
        return (
            "# Decision Memo\n\nUncited paragraph.",
            [
                CitationIssue(
                    issue_type="uncited_paragraph",
                    location="Paragraph 1",
                    detail="Forced failure for test coverage.",
                )
            ],
        )

    monkeypatch.setattr("dossier_agent.workflow.finalize_memo_markdown", fake_finalize_memo_markdown)

    resume_job = repo.enqueue_job(
        RunJob(
            run_id=state.run_id,
            job_type="resume_run",
            payload={
                "approved": True,
                "actions": [
                    ReviewAction(
                        action_type="resolve_conflict",
                        target_id=state.conflicts[0].id,
                        detail={
                            "resolution": "keep_a",
                            "user_rationale": "Prefer issuer-reported data for this test.",
                        },
                    ).model_dump(mode="json")
                ],
            },
        )
    )

    processed = worker.run_until_idle()

    assert processed == 1
    failed_job = repo.get_job(resume_job.job_id)
    assert failed_job.status == "failed"
    failed_state = workflow.get_run(state.run_id)
    assert failed_state.status == "failed"
    assert failed_state.citation_issues
    assert failed_state.final_memo is None
    assert "Citation integrity checks failed" in failed_state.error


def test_repository_does_not_claim_two_active_jobs_for_same_run() -> None:
    question, sources = load_demo_sources()
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    state = workflow.initialize_run(question, sources)
    repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run"))
    repo.enqueue_job(RunJob(run_id=state.run_id, job_type="resume_run"))

    first = repo.claim_next_job()
    second = repo.claim_next_job()

    assert first is not None
    assert second is None
