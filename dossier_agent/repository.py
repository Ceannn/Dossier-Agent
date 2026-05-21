from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import Lock
from typing import Protocol

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from dossier_agent.config import Settings
from dossier_agent.db import get_connection
from dossier_agent.models import ArtifactVersion, BenchmarkSnapshotRecord, EvalRecord, InterviewDemoBundle, NotificationRecord, OpsAnomaly, OpsCycleRecord, PortfolioDigestRecord, PromptEvalSuiteRecord, ProviderCallRecord, QueueReclaimReport, ReviewDecision, RunEvent, RunJob, RunState, SLAPolicyOverrideRecord, WeeklyOpsReportRecord, utcnow


class RunRepository(Protocol):
    def create_run(self, state: RunState) -> RunState: ...

    def update_run(self, state: RunState) -> RunState: ...

    def get_run(self, run_id: str) -> RunState | None: ...

    def list_runs(self, limit: int = 100) -> list[RunState]: ...

    def save_review_decision(self, decision: ReviewDecision) -> None: ...

    def enqueue_job(self, job: RunJob) -> RunJob: ...

    def get_job(self, job_id: str) -> RunJob | None: ...

    def get_active_job(self, run_id: str) -> RunJob | None: ...

    def claim_next_job(self, now: datetime | None = None) -> RunJob | None: ...

    def complete_job(self, job_id: str) -> RunJob | None: ...

    def fail_job(self, job_id: str, error: str) -> RunJob | None: ...

    def reclaim_stale_jobs(
        self,
        lease_timeout_seconds: int,
        max_attempts: int,
        now: datetime | None = None,
    ) -> QueueReclaimReport: ...

    def save_eval_result(self, record: EvalRecord) -> EvalRecord: ...

    def list_eval_results(self, run_id: str) -> list[EvalRecord]: ...

    def save_artifact_version(self, version: ArtifactVersion) -> ArtifactVersion: ...

    def list_artifact_versions(self, run_id: str) -> list[ArtifactVersion]: ...

    def save_run_event(self, event: RunEvent) -> RunEvent: ...

    def list_run_events(self, run_id: str) -> list[RunEvent]: ...

    def save_notification(self, record: NotificationRecord) -> NotificationRecord: ...

    def list_notifications(self, target_actor_id: str | None = None, limit: int = 100) -> list[NotificationRecord]: ...

    def acknowledge_notification(self, notification_id: str, acknowledged_at: datetime | None = None) -> NotificationRecord | None: ...

    def save_portfolio_digest(self, record: PortfolioDigestRecord) -> PortfolioDigestRecord: ...

    def list_portfolio_digests(self, actor_id: str, limit: int = 50) -> list[PortfolioDigestRecord]: ...

    def save_benchmark_snapshot(self, record: BenchmarkSnapshotRecord) -> BenchmarkSnapshotRecord: ...

    def list_benchmark_snapshots(self, actor_id: str, limit: int = 50) -> list[BenchmarkSnapshotRecord]: ...

    def save_ops_cycle_record(self, record: OpsCycleRecord) -> OpsCycleRecord: ...

    def list_ops_cycle_records(self, actor_id: str | None = None, limit: int = 50) -> list[OpsCycleRecord]: ...

    def save_ops_anomaly(self, record: OpsAnomaly) -> OpsAnomaly: ...

    def list_ops_anomalies(self, actor_id: str | None = None, limit: int = 100) -> list[OpsAnomaly]: ...

    def acknowledge_ops_anomaly(self, anomaly_id: str, acknowledged_at: datetime | None = None) -> OpsAnomaly | None: ...

    def resolve_ops_anomaly(
        self,
        anomaly_id: str,
        resolved_by: str,
        resolution_note: str,
        resolved_at: datetime | None = None,
    ) -> OpsAnomaly | None: ...

    def save_sla_policy_override(self, record: SLAPolicyOverrideRecord) -> SLAPolicyOverrideRecord: ...

    def list_sla_policy_overrides(self, actor_id: str | None = None, limit: int = 100) -> list[SLAPolicyOverrideRecord]: ...

    def save_weekly_ops_report(self, record: WeeklyOpsReportRecord) -> WeeklyOpsReportRecord: ...

    def list_weekly_ops_reports(self, actor_id: str, limit: int = 50) -> list[WeeklyOpsReportRecord]: ...

    def save_prompt_eval_suite(self, record: PromptEvalSuiteRecord) -> PromptEvalSuiteRecord: ...

    def list_prompt_eval_suites(self, actor_id: str | None = None, limit: int = 50) -> list[PromptEvalSuiteRecord]: ...

    def save_interview_demo_bundle(self, record: InterviewDemoBundle) -> InterviewDemoBundle: ...

    def list_interview_demo_bundles(self, actor_id: str, limit: int = 20) -> list[InterviewDemoBundle]: ...

    def save_provider_call_record(self, record: ProviderCallRecord) -> ProviderCallRecord: ...

    def list_provider_call_records(self, run_id: str | None = None, limit: int = 1000) -> list[ProviderCallRecord]: ...


class PostgresRunRepository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create_run(self, state: RunState) -> RunState:
        payload = state.model_dump(mode="json")
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO runs (
                    run_id, question, sources_json, status, current_step,
                    state_json, artifact_markdown, error, owner_id, reviewer_id, review_stage,
                    provider_mode, provider_model, provider_profile,
                    priority, due_at, owner_submission_note, reviewer_decision_note,
                    submitted_for_review_at, review_decision_at, created_at, updated_at, completed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    state.run_id,
                    state.question,
                    Jsonb([source.model_dump(mode="json") for source in state.sources]),
                    state.status,
                    state.current_step,
                    Jsonb(payload),
                    None,
                    state.error,
                    state.owner_id,
                    state.reviewer_id,
                    state.review_stage,
                    state.provider_mode,
                    state.provider_model,
                    state.provider_profile,
                    state.priority,
                    state.due_at,
                    state.owner_submission_note,
                    state.reviewer_decision_note,
                    state.submitted_for_review_at,
                    state.review_decision_at,
                    state.created_at,
                    state.updated_at,
                    state.completed_at,
                ),
            )
            conn.commit()
        return state

    def update_run(self, state: RunState) -> RunState:
        state.touch()
        payload = state.model_dump(mode="json")
        artifact_markdown = state.final_memo.markdown if state.final_memo else None
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE runs
                SET status = %s,
                    current_step = %s,
                    state_json = %s,
                    artifact_markdown = %s,
                    error = %s,
                    owner_id = %s,
                    reviewer_id = %s,
                    review_stage = %s,
                    provider_mode = %s,
                    provider_model = %s,
                    provider_profile = %s,
                    priority = %s,
                    due_at = %s,
                    owner_submission_note = %s,
                    reviewer_decision_note = %s,
                    submitted_for_review_at = %s,
                    review_decision_at = %s,
                    updated_at = %s,
                    completed_at = %s
                WHERE run_id = %s
                """,
                (
                    state.status,
                    state.current_step,
                    Jsonb(payload),
                    artifact_markdown,
                    state.error,
                    state.owner_id,
                    state.reviewer_id,
                    state.review_stage,
                    state.provider_mode,
                    state.provider_model,
                    state.provider_profile,
                    state.priority,
                    state.due_at,
                    state.owner_submission_note,
                    state.reviewer_decision_note,
                    state.submitted_for_review_at,
                    state.review_decision_at,
                    state.updated_at,
                    state.completed_at,
                    state.run_id,
                ),
            )
            conn.commit()
        return state

    def get_run(self, run_id: str) -> RunState | None:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT state_json FROM runs WHERE run_id = %s", (run_id,))
            row = cur.fetchone()
        if not row:
            return None
        return RunState.model_validate(row["state_json"])

    def list_runs(self, limit: int = 100) -> list[RunState]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT state_json FROM runs ORDER BY updated_at DESC LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall()
        return [RunState.model_validate(row["state_json"]) for row in rows]

    def save_review_decision(self, decision: ReviewDecision) -> None:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO review_decisions (
                    run_id, approved, actions_json, approved_evidence_ids_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    decision.run_id,
                    decision.approved,
                    Jsonb([action.model_dump(mode="json") for action in decision.actions]),
                    Jsonb(decision.approved_evidence_ids),
                    decision.approved_at or utcnow(),
                ),
            )
            conn.commit()

    def enqueue_job(self, job: RunJob) -> RunJob:
        payload = job.model_dump(mode="json")
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO run_jobs (
                    job_id, run_id, job_type, payload_json, status, attempt_count,
                    available_at, claimed_at, finished_at, last_error, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    job.job_id,
                    job.run_id,
                    job.job_type,
                    Jsonb(job.payload),
                    job.status,
                    job.attempt_count,
                    job.available_at,
                    job.claimed_at,
                    job.finished_at,
                    job.last_error,
                    job.created_at,
                    job.updated_at,
                ),
            )
            conn.commit()
        return RunJob.model_validate(payload)

    def get_job(self, job_id: str) -> RunJob | None:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM run_jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
        if not row:
            return None
        return self._build_job(row)

    def get_active_job(self, run_id: str) -> RunJob | None:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT * FROM run_jobs
                WHERE run_id = %s AND status IN ('pending', 'running')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (run_id,),
            )
            row = cur.fetchone()
        if not row:
            return None
        return self._build_job(row)

    def claim_next_job(self, now: datetime | None = None) -> RunJob | None:
        claimed_at = now or utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH next_job AS (
                    SELECT job_id
                    FROM run_jobs
                    WHERE status = 'pending'
                      AND available_at <= %s
                      AND NOT EXISTS (
                          SELECT 1
                          FROM run_jobs running
                          WHERE running.run_id = run_jobs.run_id
                            AND running.status = 'running'
                      )
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE run_jobs
                SET status = 'running',
                    attempt_count = attempt_count + 1,
                    claimed_at = %s,
                    updated_at = %s
                WHERE job_id IN (SELECT job_id FROM next_job)
                RETURNING *
                """,
                (claimed_at, claimed_at, claimed_at),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return self._build_job(row)

    def complete_job(self, job_id: str) -> RunJob | None:
        finished_at = utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE run_jobs
                SET status = 'completed',
                    finished_at = %s,
                    last_error = NULL,
                    updated_at = %s
                WHERE job_id = %s
                RETURNING *
                """,
                (finished_at, finished_at, job_id),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return self._build_job(row)

    def fail_job(self, job_id: str, error: str) -> RunJob | None:
        finished_at = utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE run_jobs
                SET status = 'failed',
                    finished_at = %s,
                    last_error = %s,
                    updated_at = %s
                WHERE job_id = %s
                RETURNING *
                """,
                (finished_at, error, finished_at, job_id),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return self._build_job(row)

    def reclaim_stale_jobs(
        self,
        lease_timeout_seconds: int,
        max_attempts: int,
        now: datetime | None = None,
    ) -> QueueReclaimReport:
        reclaimed_at = now or utcnow()
        cutoff = reclaimed_at - timedelta(seconds=max(lease_timeout_seconds, 1))
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE run_jobs
                SET status = 'failed',
                    finished_at = %s,
                    last_error = %s,
                    updated_at = %s
                WHERE status = 'running'
                  AND claimed_at IS NOT NULL
                  AND claimed_at < %s
                  AND attempt_count >= %s
                RETURNING job_id
                """,
                (reclaimed_at, "Queue lease expired; max attempts exhausted.", reclaimed_at, cutoff, max_attempts),
            )
            failed_rows = cur.fetchall()
            cur.execute(
                """
                UPDATE run_jobs
                SET status = 'pending',
                    claimed_at = NULL,
                    last_error = %s,
                    updated_at = %s,
                    available_at = %s
                WHERE status = 'running'
                  AND claimed_at IS NOT NULL
                  AND claimed_at < %s
                  AND attempt_count < %s
                RETURNING job_id
                """,
                ("Queue lease expired; reclaimed for retry.", reclaimed_at, reclaimed_at, cutoff, max_attempts),
            )
            reclaimed_rows = cur.fetchall()
            conn.commit()
        return QueueReclaimReport(
            reclaimed_jobs=len(reclaimed_rows),
            failed_jobs=len(failed_rows),
            lease_timeout_seconds=lease_timeout_seconds,
            max_attempts=max_attempts,
            job_ids=[str(row["job_id"]) for row in [*failed_rows, *reclaimed_rows]],
            summary={
                "cutoff": cutoff.isoformat(),
                "failed_job_ids": [str(row["job_id"]) for row in failed_rows],
                "reclaimed_job_ids": [str(row["job_id"]) for row in reclaimed_rows],
            },
        )

    def save_eval_result(self, record: EvalRecord) -> EvalRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eval_results (
                    eval_id, run_id, eval_type, result_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    record.eval_id,
                    record.run_id,
                    record.eval_type,
                    Jsonb(record.result),
                    record.created_at,
                ),
            )
            conn.commit()
        return EvalRecord.model_validate(record.model_dump(mode="json"))

    def list_eval_results(self, run_id: str) -> list[EvalRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT eval_id, run_id, eval_type, result_json, created_at
                FROM eval_results
                WHERE run_id = %s
                ORDER BY created_at DESC
                """,
                (run_id,),
            )
            rows = cur.fetchall()
        return [
            EvalRecord.model_validate(
                {
                    "eval_id": str(row["eval_id"]),
                    "run_id": str(row["run_id"]),
                    "eval_type": row["eval_type"],
                    "result": row["result_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_artifact_version(self, version: ArtifactVersion) -> ArtifactVersion:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO artifact_versions (
                    version_id, run_id, markdown, section_markdown_json, citation_ids_json,
                    source, regenerated_section_id, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    version.version_id,
                    version.run_id,
                    version.markdown,
                    Jsonb(version.section_markdown),
                    Jsonb(version.citation_ids),
                    version.source,
                    version.regenerated_section_id,
                    version.created_at,
                ),
            )
            conn.commit()
        return ArtifactVersion.model_validate(version.model_dump(mode="json"))

    def list_artifact_versions(self, run_id: str) -> list[ArtifactVersion]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT version_id, run_id, markdown, section_markdown_json, citation_ids_json,
                       source, regenerated_section_id, created_at
                FROM artifact_versions
                WHERE run_id = %s
                ORDER BY created_at DESC
                """,
                (run_id,),
            )
            rows = cur.fetchall()
        return [
            ArtifactVersion.model_validate(
                {
                    "version_id": str(row["version_id"]),
                    "run_id": str(row["run_id"]),
                    "markdown": row["markdown"],
                    "section_markdown": row["section_markdown_json"],
                    "citation_ids": row["citation_ids_json"],
                    "source": row["source"],
                    "regenerated_section_id": row["regenerated_section_id"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_run_event(self, event: RunEvent) -> RunEvent:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO run_events (
                    event_id, run_id, actor_id, event_type, payload_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.actor_id,
                    event.event_type,
                    Jsonb(event.payload),
                    event.created_at,
                ),
            )
            conn.commit()
        return RunEvent.model_validate(event.model_dump(mode="json"))

    def list_run_events(self, run_id: str) -> list[RunEvent]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT event_id, run_id, actor_id, event_type, payload_json, created_at
                FROM run_events
                WHERE run_id = %s
                ORDER BY created_at ASC
                """,
                (run_id,),
            )
            rows = cur.fetchall()
        return [
            RunEvent.model_validate(
                {
                    "event_id": str(row["event_id"]),
                    "run_id": str(row["run_id"]),
                    "actor_id": row["actor_id"],
                    "event_type": row["event_type"],
                    "payload": row["payload_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_notification(self, record: NotificationRecord) -> NotificationRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO notifications (
                    notification_id, run_id, actor_id, target_actor_id, category, channel,
                    severity, title, message, payload_json, status, created_at, acknowledged_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.notification_id,
                    record.run_id,
                    record.actor_id,
                    record.target_actor_id,
                    record.category,
                    record.channel,
                    record.severity,
                    record.title,
                    record.message,
                    Jsonb(record.payload),
                    record.status,
                    record.created_at,
                    record.acknowledged_at,
                ),
            )
            conn.commit()
        return NotificationRecord.model_validate(record.model_dump(mode="json"))

    def list_notifications(self, target_actor_id: str | None = None, limit: int = 100) -> list[NotificationRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if target_actor_id:
                cur.execute(
                    """
                    SELECT notification_id, run_id, actor_id, target_actor_id, category, channel,
                           severity, title, message, payload_json, status, created_at, acknowledged_at
                    FROM notifications
                    WHERE target_actor_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (target_actor_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT notification_id, run_id, actor_id, target_actor_id, category, channel,
                           severity, title, message, payload_json, status, created_at, acknowledged_at
                    FROM notifications
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            NotificationRecord.model_validate(
                {
                    "notification_id": str(row["notification_id"]),
                    "run_id": str(row["run_id"]) if row["run_id"] else None,
                    "actor_id": row["actor_id"],
                    "target_actor_id": row["target_actor_id"],
                    "category": row["category"],
                    "channel": row["channel"],
                    "severity": row["severity"],
                    "title": row["title"],
                    "message": row["message"],
                    "payload": row["payload_json"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "acknowledged_at": row["acknowledged_at"],
                }
            )
            for row in rows
        ]

    def acknowledge_notification(self, notification_id: str, acknowledged_at: datetime | None = None) -> NotificationRecord | None:
        acknowledged = acknowledged_at or utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE notifications
                SET status = 'acknowledged',
                    acknowledged_at = %s
                WHERE notification_id = %s
                RETURNING notification_id, run_id, actor_id, target_actor_id, category, channel,
                          severity, title, message, payload_json, status, created_at, acknowledged_at
                """,
                (acknowledged, notification_id),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return NotificationRecord.model_validate(
            {
                "notification_id": str(row["notification_id"]),
                "run_id": str(row["run_id"]) if row["run_id"] else None,
                "actor_id": row["actor_id"],
                "target_actor_id": row["target_actor_id"],
                "category": row["category"],
                "channel": row["channel"],
                "severity": row["severity"],
                "title": row["title"],
                "message": row["message"],
                "payload": row["payload_json"],
                "status": row["status"],
                "created_at": row["created_at"],
                "acknowledged_at": row["acknowledged_at"],
            }
        )

    def save_portfolio_digest(self, record: PortfolioDigestRecord) -> PortfolioDigestRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO portfolio_digests (
                    digest_id, actor_id, title, markdown, summary_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    record.digest_id,
                    record.actor_id,
                    record.title,
                    record.markdown,
                    Jsonb(record.summary),
                    record.created_at,
                ),
            )
            conn.commit()
        return PortfolioDigestRecord.model_validate(record.model_dump(mode="json"))

    def list_portfolio_digests(self, actor_id: str, limit: int = 50) -> list[PortfolioDigestRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT digest_id, actor_id, title, markdown, summary_json, created_at
                FROM portfolio_digests
                WHERE actor_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (actor_id, limit),
            )
            rows = cur.fetchall()
        return [
            PortfolioDigestRecord.model_validate(
                {
                    "digest_id": str(row["digest_id"]),
                    "actor_id": row["actor_id"],
                    "title": row["title"],
                    "markdown": row["markdown"],
                    "summary": row["summary_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_benchmark_snapshot(self, record: BenchmarkSnapshotRecord) -> BenchmarkSnapshotRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO benchmark_snapshots (
                    snapshot_id, actor_id, title, markdown, rows_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    record.snapshot_id,
                    record.actor_id,
                    record.title,
                    record.markdown,
                    Jsonb([row.model_dump(mode="json") for row in record.rows]),
                    record.created_at,
                ),
            )
            conn.commit()
        return BenchmarkSnapshotRecord.model_validate(record.model_dump(mode="json"))

    def list_benchmark_snapshots(self, actor_id: str, limit: int = 50) -> list[BenchmarkSnapshotRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT snapshot_id, actor_id, title, markdown, rows_json, created_at
                FROM benchmark_snapshots
                WHERE actor_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (actor_id, limit),
            )
            rows = cur.fetchall()
        return [
            BenchmarkSnapshotRecord.model_validate(
                {
                    "snapshot_id": str(row["snapshot_id"]),
                    "actor_id": row["actor_id"],
                    "title": row["title"],
                    "markdown": row["markdown"],
                    "rows": row["rows_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_ops_cycle_record(self, record: OpsCycleRecord) -> OpsCycleRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ops_cycle_records (
                    cycle_id, scope, requested_by, actor_id, actor_count,
                    total_notifications, digests_created, benchmarks_exported, results_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.cycle_id,
                    record.scope,
                    record.requested_by,
                    record.actor_id,
                    record.actor_count,
                    record.total_notifications,
                    record.digests_created,
                    record.benchmarks_exported,
                    Jsonb([item.model_dump(mode="json") for item in record.results]),
                    record.created_at,
                ),
            )
            conn.commit()
        return OpsCycleRecord.model_validate(record.model_dump(mode="json"))

    def list_ops_cycle_records(self, actor_id: str | None = None, limit: int = 50) -> list[OpsCycleRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if actor_id:
                cur.execute(
                    """
                    SELECT cycle_id, scope, requested_by, actor_id, actor_count,
                           total_notifications, digests_created, benchmarks_exported, results_json, created_at
                    FROM ops_cycle_records
                    WHERE actor_id = %s OR scope = 'all_actors'
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (actor_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT cycle_id, scope, requested_by, actor_id, actor_count,
                           total_notifications, digests_created, benchmarks_exported, results_json, created_at
                    FROM ops_cycle_records
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            OpsCycleRecord.model_validate(
                {
                    "cycle_id": str(row["cycle_id"]),
                    "scope": row["scope"],
                    "requested_by": row["requested_by"],
                    "actor_id": row["actor_id"],
                    "actor_count": row["actor_count"],
                    "total_notifications": row["total_notifications"],
                    "digests_created": row["digests_created"],
                    "benchmarks_exported": row["benchmarks_exported"],
                    "results": row["results_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_ops_anomaly(self, record: OpsAnomaly) -> OpsAnomaly:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ops_anomalies (
                    anomaly_id, actor_id, severity, category, title, detail, metric,
                    current_value, previous_value, status, created_at, acknowledged_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.anomaly_id,
                    record.actor_id,
                    record.severity,
                    record.category,
                    record.title,
                    record.detail,
                    record.metric,
                    record.current_value,
                    record.previous_value,
                    record.status,
                    record.created_at,
                    record.acknowledged_at,
                ),
            )
            conn.commit()
        return OpsAnomaly.model_validate(record.model_dump(mode="json"))

    def list_ops_anomalies(self, actor_id: str | None = None, limit: int = 100) -> list[OpsAnomaly]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if actor_id:
                cur.execute(
                    """
                    SELECT anomaly_id, actor_id, severity, category, title, detail, metric,
                           current_value, previous_value, status, created_at, acknowledged_at,
                           resolution_note, resolved_by, resolved_at
                    FROM ops_anomalies
                    WHERE actor_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (actor_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT anomaly_id, actor_id, severity, category, title, detail, metric,
                           current_value, previous_value, status, created_at, acknowledged_at,
                           resolution_note, resolved_by, resolved_at
                    FROM ops_anomalies
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            OpsAnomaly.model_validate(
                {
                    "anomaly_id": str(row["anomaly_id"]),
                    "actor_id": row["actor_id"],
                    "severity": row["severity"],
                    "category": row["category"],
                    "title": row["title"],
                    "detail": row["detail"],
                    "metric": row["metric"],
                    "current_value": row["current_value"],
                    "previous_value": row["previous_value"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "acknowledged_at": row["acknowledged_at"],
                    "resolution_note": row["resolution_note"],
                    "resolved_by": row["resolved_by"],
                    "resolved_at": row["resolved_at"],
                }
            )
            for row in rows
        ]

    def acknowledge_ops_anomaly(self, anomaly_id: str, acknowledged_at: datetime | None = None) -> OpsAnomaly | None:
        acknowledged = acknowledged_at or utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE ops_anomalies
                SET status = 'acknowledged',
                    acknowledged_at = %s
                WHERE anomaly_id = %s
                RETURNING anomaly_id, actor_id, severity, category, title, detail, metric,
                          current_value, previous_value, status, created_at, acknowledged_at,
                          resolution_note, resolved_by, resolved_at
                """,
                (acknowledged, anomaly_id),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return OpsAnomaly.model_validate(
            {
                "anomaly_id": str(row["anomaly_id"]),
                "actor_id": row["actor_id"],
                "severity": row["severity"],
                "category": row["category"],
                "title": row["title"],
                "detail": row["detail"],
                "metric": row["metric"],
                "current_value": row["current_value"],
                "previous_value": row["previous_value"],
                "status": row["status"],
                "created_at": row["created_at"],
                "acknowledged_at": row["acknowledged_at"],
                "resolution_note": row["resolution_note"],
                "resolved_by": row["resolved_by"],
                "resolved_at": row["resolved_at"],
            }
        )

    def resolve_ops_anomaly(
        self,
        anomaly_id: str,
        resolved_by: str,
        resolution_note: str,
        resolved_at: datetime | None = None,
    ) -> OpsAnomaly | None:
        resolved = resolved_at or utcnow()
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE ops_anomalies
                SET status = 'resolved',
                    resolution_note = %s,
                    resolved_by = %s,
                    resolved_at = %s
                WHERE anomaly_id = %s
                RETURNING anomaly_id, actor_id, severity, category, title, detail, metric,
                          current_value, previous_value, status, created_at, acknowledged_at,
                          resolution_note, resolved_by, resolved_at
                """,
                (resolution_note, resolved_by, resolved, anomaly_id),
            )
            row = cur.fetchone()
            conn.commit()
        if not row:
            return None
        return OpsAnomaly.model_validate(
            {
                "anomaly_id": str(row["anomaly_id"]),
                "actor_id": row["actor_id"],
                "severity": row["severity"],
                "category": row["category"],
                "title": row["title"],
                "detail": row["detail"],
                "metric": row["metric"],
                "current_value": row["current_value"],
                "previous_value": row["previous_value"],
                "status": row["status"],
                "created_at": row["created_at"],
                "acknowledged_at": row["acknowledged_at"],
                "resolution_note": row["resolution_note"],
                "resolved_by": row["resolved_by"],
                "resolved_at": row["resolved_at"],
            }
        )

    def save_sla_policy_override(self, record: SLAPolicyOverrideRecord) -> SLAPolicyOverrideRecord:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO sla_policy_overrides (
                    override_id, actor_id, priority, owner_wait_hours, reviewer_wait_hours,
                    overdue_critical_hours, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (actor_id, priority)
                DO UPDATE SET
                    owner_wait_hours = EXCLUDED.owner_wait_hours,
                    reviewer_wait_hours = EXCLUDED.reviewer_wait_hours,
                    overdue_critical_hours = EXCLUDED.overdue_critical_hours,
                    updated_at = EXCLUDED.updated_at
                RETURNING override_id, actor_id, priority, owner_wait_hours, reviewer_wait_hours,
                          overdue_critical_hours, created_at, updated_at
                """,
                (
                    record.override_id,
                    record.actor_id,
                    record.priority,
                    record.owner_wait_hours,
                    record.reviewer_wait_hours,
                    record.overdue_critical_hours,
                    record.created_at,
                    record.updated_at,
                ),
            )
            row = cur.fetchone()
            conn.commit()
        return SLAPolicyOverrideRecord.model_validate(
            {
                "override_id": str(row["override_id"]),
                "actor_id": row["actor_id"],
                "priority": row["priority"],
                "owner_wait_hours": row["owner_wait_hours"],
                "reviewer_wait_hours": row["reviewer_wait_hours"],
                "overdue_critical_hours": row["overdue_critical_hours"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
        )

    def list_sla_policy_overrides(self, actor_id: str | None = None, limit: int = 100) -> list[SLAPolicyOverrideRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if actor_id:
                cur.execute(
                    """
                    SELECT override_id, actor_id, priority, owner_wait_hours, reviewer_wait_hours,
                           overdue_critical_hours, created_at, updated_at
                    FROM sla_policy_overrides
                    WHERE actor_id = %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (actor_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT override_id, actor_id, priority, owner_wait_hours, reviewer_wait_hours,
                           overdue_critical_hours, created_at, updated_at
                    FROM sla_policy_overrides
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            SLAPolicyOverrideRecord.model_validate(
                {
                    "override_id": str(row["override_id"]),
                    "actor_id": row["actor_id"],
                    "priority": row["priority"],
                    "owner_wait_hours": row["owner_wait_hours"],
                    "reviewer_wait_hours": row["reviewer_wait_hours"],
                    "overdue_critical_hours": row["overdue_critical_hours"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
            for row in rows
        ]

    def save_weekly_ops_report(self, record: WeeklyOpsReportRecord) -> WeeklyOpsReportRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO weekly_ops_reports (
                    report_id, actor_id, title, markdown, summary_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    record.report_id,
                    record.actor_id,
                    record.title,
                    record.markdown,
                    Jsonb(record.summary),
                    record.created_at,
                ),
            )
            conn.commit()
        return WeeklyOpsReportRecord.model_validate(record.model_dump(mode="json"))

    def list_weekly_ops_reports(self, actor_id: str, limit: int = 50) -> list[WeeklyOpsReportRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT report_id, actor_id, title, markdown, summary_json, created_at
                FROM weekly_ops_reports
                WHERE actor_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (actor_id, limit),
            )
            rows = cur.fetchall()
        return [
            WeeklyOpsReportRecord.model_validate(
                {
                    "report_id": str(row["report_id"]),
                    "actor_id": row["actor_id"],
                    "title": row["title"],
                    "markdown": row["markdown"],
                    "summary": row["summary_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_prompt_eval_suite(self, record: PromptEvalSuiteRecord) -> PromptEvalSuiteRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO prompt_eval_suites (
                    suite_id, actor_id, provider_mode, provider_model, provider_profile,
                    summaries_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.suite_id,
                    record.actor_id,
                    record.provider_mode,
                    record.provider_model,
                    record.provider_profile,
                    Jsonb([summary.model_dump(mode="json") for summary in record.summaries]),
                    record.created_at,
                ),
            )
            conn.commit()
        return PromptEvalSuiteRecord.model_validate(record.model_dump(mode="json"))

    def list_prompt_eval_suites(self, actor_id: str | None = None, limit: int = 50) -> list[PromptEvalSuiteRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if actor_id:
                cur.execute(
                    """
                    SELECT suite_id, actor_id, provider_mode, provider_model, provider_profile,
                           summaries_json, created_at
                    FROM prompt_eval_suites
                    WHERE actor_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (actor_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT suite_id, actor_id, provider_mode, provider_model, provider_profile,
                           summaries_json, created_at
                    FROM prompt_eval_suites
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            PromptEvalSuiteRecord.model_validate(
                {
                    "suite_id": str(row["suite_id"]),
                    "actor_id": row["actor_id"],
                    "provider_mode": row["provider_mode"],
                    "provider_model": row["provider_model"],
                    "provider_profile": row["provider_profile"],
                    "summaries": row["summaries_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_interview_demo_bundle(self, record: InterviewDemoBundle) -> InterviewDemoBundle:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO interview_demo_bundles (
                    bundle_id, generated_by, title, markdown, artifacts_json, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    record.bundle_id,
                    record.generated_by,
                    record.title,
                    record.markdown,
                    Jsonb(record.artifacts),
                    record.created_at,
                ),
            )
            conn.commit()
        return InterviewDemoBundle.model_validate(record.model_dump(mode="json"))

    def list_interview_demo_bundles(self, actor_id: str, limit: int = 20) -> list[InterviewDemoBundle]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT bundle_id, generated_by, title, markdown, artifacts_json, created_at
                FROM interview_demo_bundles
                WHERE generated_by = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (actor_id, limit),
            )
            rows = cur.fetchall()
        return [
            InterviewDemoBundle.model_validate(
                {
                    "bundle_id": str(row["bundle_id"]),
                    "generated_by": row["generated_by"],
                    "title": row["title"],
                    "markdown": row["markdown"],
                    "artifacts": row["artifacts_json"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    def save_provider_call_record(self, record: ProviderCallRecord) -> ProviderCallRecord:
        with get_connection(self.settings) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO provider_call_records (
                    call_id, run_id, model, stage, operation, cache_status, duration_ms,
                    prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                    status, error, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (call_id) DO UPDATE SET
                    run_id = EXCLUDED.run_id,
                    stage = EXCLUDED.stage,
                    operation = EXCLUDED.operation
                """,
                (
                    record.call_id,
                    record.run_id,
                    record.model,
                    record.stage,
                    record.operation,
                    record.cache_status,
                    record.duration_ms,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.total_tokens,
                    record.estimated_cost_usd,
                    record.status,
                    record.error,
                    record.created_at,
                ),
            )
            conn.commit()
        return ProviderCallRecord.model_validate(record.model_dump(mode="json"))

    def list_provider_call_records(self, run_id: str | None = None, limit: int = 1000) -> list[ProviderCallRecord]:
        with get_connection(self.settings) as conn, conn.cursor(row_factory=dict_row) as cur:
            if run_id:
                cur.execute(
                    """
                    SELECT call_id, run_id, model, stage, operation, cache_status, duration_ms,
                           prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                           status, error, created_at
                    FROM provider_call_records
                    WHERE run_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (run_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT call_id, run_id, model, stage, operation, cache_status, duration_ms,
                           prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                           status, error, created_at
                    FROM provider_call_records
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            ProviderCallRecord.model_validate(
                {
                    "call_id": str(row["call_id"]),
                    "run_id": str(row["run_id"]) if row["run_id"] else None,
                    "model": row["model"],
                    "stage": row["stage"],
                    "operation": row["operation"],
                    "cache_status": row["cache_status"],
                    "duration_ms": row["duration_ms"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "total_tokens": row["total_tokens"],
                    "estimated_cost_usd": row["estimated_cost_usd"],
                    "status": row["status"],
                    "error": row["error"],
                    "created_at": row["created_at"],
                }
            )
            for row in rows
        ]

    @staticmethod
    def _build_job(row: dict) -> RunJob:
        return RunJob.model_validate(
            {
                "job_id": str(row["job_id"]),
                "run_id": str(row["run_id"]),
                "job_type": row["job_type"],
                "payload": row["payload_json"],
                "status": row["status"],
                "attempt_count": row["attempt_count"],
                "available_at": row["available_at"],
                "claimed_at": row["claimed_at"],
                "finished_at": row["finished_at"],
                "last_error": row["last_error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
        )


@dataclass
class InMemoryRunRepository:
    runs: dict[str, RunState] = field(default_factory=dict)
    decisions: list[ReviewDecision] = field(default_factory=list)
    jobs: dict[str, RunJob] = field(default_factory=dict)
    eval_results: list[EvalRecord] = field(default_factory=list)
    artifact_versions: list[ArtifactVersion] = field(default_factory=list)
    run_events: list[RunEvent] = field(default_factory=list)
    notifications: list[NotificationRecord] = field(default_factory=list)
    portfolio_digests: list[PortfolioDigestRecord] = field(default_factory=list)
    benchmark_snapshots: list[BenchmarkSnapshotRecord] = field(default_factory=list)
    ops_cycle_records: list[OpsCycleRecord] = field(default_factory=list)
    ops_anomalies: list[OpsAnomaly] = field(default_factory=list)
    sla_policy_overrides: list[SLAPolicyOverrideRecord] = field(default_factory=list)
    weekly_ops_reports: list[WeeklyOpsReportRecord] = field(default_factory=list)
    prompt_eval_suites: list[PromptEvalSuiteRecord] = field(default_factory=list)
    interview_demo_bundles: list[InterviewDemoBundle] = field(default_factory=list)
    provider_call_records: list[ProviderCallRecord] = field(default_factory=list)
    _job_lock: Lock = field(default_factory=Lock, repr=False)

    def create_run(self, state: RunState) -> RunState:
        self.runs[state.run_id] = RunState.model_validate(state.model_dump(mode="json"))
        return self.runs[state.run_id]

    def update_run(self, state: RunState) -> RunState:
        self.runs[state.run_id] = RunState.model_validate(state.model_dump(mode="json"))
        return self.runs[state.run_id]

    def get_run(self, run_id: str) -> RunState | None:
        state = self.runs.get(run_id)
        if state is None:
            return None
        return RunState.model_validate(state.model_dump(mode="json"))

    def list_runs(self, limit: int = 100) -> list[RunState]:
        ordered = sorted(
            self.runs.values(),
            key=lambda state: state.updated_at,
            reverse=True,
        )
        return [
            RunState.model_validate(state.model_dump(mode="json"))
            for state in ordered[:limit]
        ]

    def save_review_decision(self, decision: ReviewDecision) -> None:
        self.decisions.append(ReviewDecision.model_validate(decision.model_dump(mode="json")))

    def enqueue_job(self, job: RunJob) -> RunJob:
        stored = RunJob.model_validate(job.model_dump(mode="json"))
        self.jobs[stored.job_id] = stored
        return RunJob.model_validate(stored.model_dump(mode="json"))

    def get_job(self, job_id: str) -> RunJob | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return RunJob.model_validate(job.model_dump(mode="json"))

    def get_active_job(self, run_id: str) -> RunJob | None:
        active_jobs = [
            job
            for job in self.jobs.values()
            if job.run_id == run_id and job.status in {"pending", "running"}
        ]
        if not active_jobs:
            return None
        active_jobs.sort(key=lambda job: job.created_at, reverse=True)
        return RunJob.model_validate(active_jobs[0].model_dump(mode="json"))

    def claim_next_job(self, now: datetime | None = None) -> RunJob | None:
        claimed_at = now or utcnow()
        with self._job_lock:
            running_run_ids = {job.run_id for job in self.jobs.values() if job.status == "running"}
            pending_jobs = [
                job
                for job in self.jobs.values()
                if job.status == "pending" and job.available_at <= claimed_at and job.run_id not in running_run_ids
            ]
            if not pending_jobs:
                return None
            pending_jobs.sort(key=lambda job: job.created_at)
            job = pending_jobs[0]
            job.status = "running"
            job.attempt_count += 1
            job.claimed_at = claimed_at
            job.touch()
            return RunJob.model_validate(job.model_dump(mode="json"))

    def complete_job(self, job_id: str) -> RunJob | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        finished_at = utcnow()
        job.status = "completed"
        job.finished_at = finished_at
        job.last_error = None
        job.updated_at = finished_at
        return RunJob.model_validate(job.model_dump(mode="json"))

    def fail_job(self, job_id: str, error: str) -> RunJob | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        finished_at = utcnow()
        job.status = "failed"
        job.finished_at = finished_at
        job.last_error = error
        job.updated_at = finished_at
        return RunJob.model_validate(job.model_dump(mode="json"))

    def reclaim_stale_jobs(
        self,
        lease_timeout_seconds: int,
        max_attempts: int,
        now: datetime | None = None,
    ) -> QueueReclaimReport:
        reclaimed_at = now or utcnow()
        cutoff = reclaimed_at - timedelta(seconds=max(lease_timeout_seconds, 1))
        reclaimed_ids: list[str] = []
        failed_ids: list[str] = []
        with self._job_lock:
            for job in self.jobs.values():
                if job.status != "running" or job.claimed_at is None or job.claimed_at >= cutoff:
                    continue
                if job.attempt_count >= max_attempts:
                    job.status = "failed"
                    job.finished_at = reclaimed_at
                    job.last_error = "Queue lease expired; max attempts exhausted."
                    failed_ids.append(job.job_id)
                else:
                    job.status = "pending"
                    job.claimed_at = None
                    job.available_at = reclaimed_at
                    job.last_error = "Queue lease expired; reclaimed for retry."
                    reclaimed_ids.append(job.job_id)
                job.updated_at = reclaimed_at
        return QueueReclaimReport(
            reclaimed_jobs=len(reclaimed_ids),
            failed_jobs=len(failed_ids),
            lease_timeout_seconds=lease_timeout_seconds,
            max_attempts=max_attempts,
            job_ids=[*failed_ids, *reclaimed_ids],
            summary={
                "cutoff": cutoff.isoformat(),
                "failed_job_ids": failed_ids,
                "reclaimed_job_ids": reclaimed_ids,
            },
        )

    def save_eval_result(self, record: EvalRecord) -> EvalRecord:
        stored = EvalRecord.model_validate(record.model_dump(mode="json"))
        self.eval_results.append(stored)
        return EvalRecord.model_validate(stored.model_dump(mode="json"))

    def list_eval_results(self, run_id: str) -> list[EvalRecord]:
        return [
            EvalRecord.model_validate(record.model_dump(mode="json"))
            for record in self.eval_results
            if record.run_id == run_id
        ][::-1]

    def save_artifact_version(self, version: ArtifactVersion) -> ArtifactVersion:
        stored = ArtifactVersion.model_validate(version.model_dump(mode="json"))
        self.artifact_versions.append(stored)
        return ArtifactVersion.model_validate(stored.model_dump(mode="json"))

    def list_artifact_versions(self, run_id: str) -> list[ArtifactVersion]:
        return [
            ArtifactVersion.model_validate(version.model_dump(mode="json"))
            for version in self.artifact_versions
            if version.run_id == run_id
        ][::-1]

    def save_run_event(self, event: RunEvent) -> RunEvent:
        stored = RunEvent.model_validate(event.model_dump(mode="json"))
        self.run_events.append(stored)
        return RunEvent.model_validate(stored.model_dump(mode="json"))

    def list_run_events(self, run_id: str) -> list[RunEvent]:
        return [
            RunEvent.model_validate(event.model_dump(mode="json"))
            for event in self.run_events
            if event.run_id == run_id
        ]

    def save_notification(self, record: NotificationRecord) -> NotificationRecord:
        stored = NotificationRecord.model_validate(record.model_dump(mode="json"))
        self.notifications.append(stored)
        return NotificationRecord.model_validate(stored.model_dump(mode="json"))

    def list_notifications(self, target_actor_id: str | None = None, limit: int = 100) -> list[NotificationRecord]:
        rows = [
            NotificationRecord.model_validate(record.model_dump(mode="json"))
            for record in self.notifications
            if target_actor_id is None or record.target_actor_id == target_actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def acknowledge_notification(self, notification_id: str, acknowledged_at: datetime | None = None) -> NotificationRecord | None:
        for record in self.notifications:
            if record.notification_id == notification_id:
                record.status = "acknowledged"
                record.acknowledged_at = acknowledged_at or utcnow()
                return NotificationRecord.model_validate(record.model_dump(mode="json"))
        return None

    def save_portfolio_digest(self, record: PortfolioDigestRecord) -> PortfolioDigestRecord:
        stored = PortfolioDigestRecord.model_validate(record.model_dump(mode="json"))
        self.portfolio_digests.append(stored)
        return PortfolioDigestRecord.model_validate(stored.model_dump(mode="json"))

    def list_portfolio_digests(self, actor_id: str, limit: int = 50) -> list[PortfolioDigestRecord]:
        rows = [
            PortfolioDigestRecord.model_validate(record.model_dump(mode="json"))
            for record in self.portfolio_digests
            if record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_benchmark_snapshot(self, record: BenchmarkSnapshotRecord) -> BenchmarkSnapshotRecord:
        stored = BenchmarkSnapshotRecord.model_validate(record.model_dump(mode="json"))
        self.benchmark_snapshots.append(stored)
        return BenchmarkSnapshotRecord.model_validate(stored.model_dump(mode="json"))

    def list_benchmark_snapshots(self, actor_id: str, limit: int = 50) -> list[BenchmarkSnapshotRecord]:
        rows = [
            BenchmarkSnapshotRecord.model_validate(record.model_dump(mode="json"))
            for record in self.benchmark_snapshots
            if record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_ops_cycle_record(self, record: OpsCycleRecord) -> OpsCycleRecord:
        stored = OpsCycleRecord.model_validate(record.model_dump(mode="json"))
        self.ops_cycle_records.append(stored)
        return OpsCycleRecord.model_validate(stored.model_dump(mode="json"))

    def list_ops_cycle_records(self, actor_id: str | None = None, limit: int = 50) -> list[OpsCycleRecord]:
        rows = [
            OpsCycleRecord.model_validate(record.model_dump(mode="json"))
            for record in self.ops_cycle_records
            if actor_id is None or record.actor_id == actor_id or record.scope == "all_actors"
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_ops_anomaly(self, record: OpsAnomaly) -> OpsAnomaly:
        stored = OpsAnomaly.model_validate(record.model_dump(mode="json"))
        self.ops_anomalies.append(stored)
        return OpsAnomaly.model_validate(stored.model_dump(mode="json"))

    def list_ops_anomalies(self, actor_id: str | None = None, limit: int = 100) -> list[OpsAnomaly]:
        rows = [
            OpsAnomaly.model_validate(record.model_dump(mode="json"))
            for record in self.ops_anomalies
            if actor_id is None or record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def acknowledge_ops_anomaly(self, anomaly_id: str, acknowledged_at: datetime | None = None) -> OpsAnomaly | None:
        for record in self.ops_anomalies:
            if record.anomaly_id == anomaly_id:
                record.status = "acknowledged"
                record.acknowledged_at = acknowledged_at or utcnow()
                return OpsAnomaly.model_validate(record.model_dump(mode="json"))
        return None

    def resolve_ops_anomaly(
        self,
        anomaly_id: str,
        resolved_by: str,
        resolution_note: str,
        resolved_at: datetime | None = None,
    ) -> OpsAnomaly | None:
        for record in self.ops_anomalies:
            if record.anomaly_id == anomaly_id:
                record.status = "resolved"
                record.resolution_note = resolution_note
                record.resolved_by = resolved_by
                record.resolved_at = resolved_at or utcnow()
                return OpsAnomaly.model_validate(record.model_dump(mode="json"))
        return None

    def save_sla_policy_override(self, record: SLAPolicyOverrideRecord) -> SLAPolicyOverrideRecord:
        for idx, existing in enumerate(self.sla_policy_overrides):
            if existing.actor_id == record.actor_id and existing.priority == record.priority:
                updated = SLAPolicyOverrideRecord.model_validate(record.model_dump(mode="json"))
                updated.override_id = existing.override_id
                updated.created_at = existing.created_at
                self.sla_policy_overrides[idx] = updated
                return SLAPolicyOverrideRecord.model_validate(updated.model_dump(mode="json"))
        stored = SLAPolicyOverrideRecord.model_validate(record.model_dump(mode="json"))
        self.sla_policy_overrides.append(stored)
        return SLAPolicyOverrideRecord.model_validate(stored.model_dump(mode="json"))

    def list_sla_policy_overrides(self, actor_id: str | None = None, limit: int = 100) -> list[SLAPolicyOverrideRecord]:
        rows = [
            SLAPolicyOverrideRecord.model_validate(record.model_dump(mode="json"))
            for record in self.sla_policy_overrides
            if actor_id is None or record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.updated_at, reverse=True)
        return rows[:limit]

    def save_weekly_ops_report(self, record: WeeklyOpsReportRecord) -> WeeklyOpsReportRecord:
        stored = WeeklyOpsReportRecord.model_validate(record.model_dump(mode="json"))
        self.weekly_ops_reports.append(stored)
        return WeeklyOpsReportRecord.model_validate(stored.model_dump(mode="json"))

    def list_weekly_ops_reports(self, actor_id: str, limit: int = 50) -> list[WeeklyOpsReportRecord]:
        rows = [
            WeeklyOpsReportRecord.model_validate(record.model_dump(mode="json"))
            for record in self.weekly_ops_reports
            if record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_prompt_eval_suite(self, record: PromptEvalSuiteRecord) -> PromptEvalSuiteRecord:
        stored = PromptEvalSuiteRecord.model_validate(record.model_dump(mode="json"))
        self.prompt_eval_suites.append(stored)
        return PromptEvalSuiteRecord.model_validate(stored.model_dump(mode="json"))

    def list_prompt_eval_suites(self, actor_id: str | None = None, limit: int = 50) -> list[PromptEvalSuiteRecord]:
        rows = [
            PromptEvalSuiteRecord.model_validate(record.model_dump(mode="json"))
            for record in self.prompt_eval_suites
            if actor_id is None or record.actor_id == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_interview_demo_bundle(self, record: InterviewDemoBundle) -> InterviewDemoBundle:
        stored = InterviewDemoBundle.model_validate(record.model_dump(mode="json"))
        self.interview_demo_bundles.append(stored)
        return InterviewDemoBundle.model_validate(stored.model_dump(mode="json"))

    def list_interview_demo_bundles(self, actor_id: str, limit: int = 20) -> list[InterviewDemoBundle]:
        rows = [
            InterviewDemoBundle.model_validate(record.model_dump(mode="json"))
            for record in self.interview_demo_bundles
            if record.generated_by == actor_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def save_provider_call_record(self, record: ProviderCallRecord) -> ProviderCallRecord:
        stored = ProviderCallRecord.model_validate(record.model_dump(mode="json"))
        for idx, existing in enumerate(self.provider_call_records):
            if existing.call_id == stored.call_id:
                self.provider_call_records[idx] = stored
                return ProviderCallRecord.model_validate(stored.model_dump(mode="json"))
        self.provider_call_records.append(stored)
        return ProviderCallRecord.model_validate(stored.model_dump(mode="json"))

    def list_provider_call_records(self, run_id: str | None = None, limit: int = 1000) -> list[ProviderCallRecord]:
        rows = [
            ProviderCallRecord.model_validate(record.model_dump(mode="json"))
            for record in self.provider_call_records
            if run_id is None or record.run_id == run_id
        ]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]
