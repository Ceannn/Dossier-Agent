from __future__ import annotations

import time

from dossier_agent.models import ReviewAction, RunJob
from dossier_agent.repository import RunRepository
from dossier_agent.workflow import WorkflowService


class RunWorker:
    def __init__(self, repo: RunRepository, workflow: WorkflowService) -> None:
        self.repo = repo
        self.workflow = workflow

    def run_next_job(self) -> RunJob | None:
        job = self.repo.claim_next_job()
        if job is None:
            return None

        try:
            if job.job_type == "create_run":
                self.workflow.process_run(job.run_id)
            elif job.job_type == "resume_run":
                actions = [
                    ReviewAction.model_validate(action)
                    for action in job.payload.get("actions", [])
                ]
                approved = bool(job.payload.get("approved", True))
                self.workflow.process_resume_run(job.run_id, actions, approved)
            else:
                raise RuntimeError(f"Unsupported job type: {job.job_type}")
            completed = self.repo.complete_job(job.job_id)
            return completed or job
        except Exception as exc:
            error = str(exc)
            self.repo.fail_job(job.job_id, error)
            self.workflow.mark_failed(job.run_id, error)
            failed = self.repo.get_job(job.job_id)
            return failed or job

    def run_until_idle(self, max_jobs: int | None = None) -> int:
        processed = 0
        while max_jobs is None or processed < max_jobs:
            job = self.run_next_job()
            if job is None:
                break
            processed += 1
        return processed

    def poll_forever(self, poll_interval_seconds: float = 1.0) -> None:
        while True:
            processed = self.run_until_idle()
            if processed == 0:
                time.sleep(poll_interval_seconds)
