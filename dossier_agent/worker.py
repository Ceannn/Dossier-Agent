from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dossier_agent.models import ReviewAction, RunJob
from dossier_agent.repository import RunRepository
from dossier_agent.workflow import WorkflowService


class RunWorker:
    def __init__(
        self,
        repo: RunRepository,
        workflow: WorkflowService,
        concurrency: int = 1,
        max_active_jobs: int | None = None,
        lease_timeout_seconds: int = 900,
        max_attempts: int = 3,
    ) -> None:
        self.repo = repo
        self.workflow = workflow
        self.concurrency = max(1, concurrency)
        self.max_active_jobs = max_active_jobs if max_active_jobs is not None else self.concurrency
        self.lease_timeout_seconds = max(lease_timeout_seconds, 1)
        self.max_attempts = max(max_attempts, 1)

    def reclaim_stale_jobs(self):
        return self.repo.reclaim_stale_jobs(
            lease_timeout_seconds=self.lease_timeout_seconds,
            max_attempts=self.max_attempts,
        )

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
        self.reclaim_stale_jobs()
        while max_jobs is None or processed < max_jobs:
            batch_size = self.concurrency
            if self.max_active_jobs is not None:
                batch_size = min(batch_size, max(1, self.max_active_jobs))
            if max_jobs is not None:
                batch_size = min(batch_size, max_jobs - processed)
            if batch_size <= 1:
                job = self.run_next_job()
                if job is None:
                    break
                processed += 1
                continue

            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                futures = [executor.submit(self.run_next_job) for _ in range(batch_size)]
                batch_processed = 0
                for future in as_completed(futures):
                    if future.result() is not None:
                        batch_processed += 1
            if batch_processed == 0:
                break
            processed += batch_processed
        return processed

    def poll_forever(self, poll_interval_seconds: float = 1.0) -> None:
        while True:
            processed = self.run_until_idle()
            if processed == 0:
                time.sleep(poll_interval_seconds)
