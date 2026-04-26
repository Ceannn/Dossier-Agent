from __future__ import annotations

from dossier_agent.models import BenchmarkSnapshotRecord, NotificationRecord, OpsCycleActorResult, OpsCycleRecord, PortfolioDigestRecord, RunState, utcnow
from dossier_agent.services.benchmark_export import build_benchmark_snapshot
from dossier_agent.services.changes import compare_digest_records, detect_ops_anomalies
from dossier_agent.services.digest import build_portfolio_digest
from dossier_agent.services.notifications import build_notification_from_escalation, dedupe_notifications
from dossier_agent.services.ops import build_portfolio_dashboard, build_portfolio_health, build_provider_benchmark, build_queue_escalations
from dossier_agent.services.policy import apply_policy_overrides


def collect_actor_ids(states: list[RunState]) -> list[str]:
    actor_ids = {
        actor_id
        for state in states
        for actor_id in (state.owner_id, state.reviewer_id)
        if actor_id
    }
    return sorted(actor_ids)


def _today_suffix() -> str:
    return utcnow().date().isoformat()


def run_actor_ops_cycle(actor_id: str, workflow) -> OpsCycleActorResult:
    all_states = workflow.repo.list_runs(limit=500)
    states = [state for state in all_states if actor_id in {state.owner_id, state.reviewer_id}]
    events_by_run = {state.run_id: workflow.get_timeline(state.run_id) for state in states}
    evals_by_run = {state.run_id: workflow.repo.list_eval_results(state.run_id) for state in states}
    policy = apply_policy_overrides(actor_id, workflow.repo.list_sla_policy_overrides(actor_id=actor_id, limit=20))

    escalations = build_queue_escalations(states, events_by_run, policy_summary=policy)
    existing_notifications = workflow.repo.list_notifications(target_actor_id=actor_id, limit=500)
    notification_candidates = [build_notification_from_escalation(item) for item in escalations]
    new_notifications = dedupe_notifications(notification_candidates, existing_notifications)
    saved_notifications = [workflow.repo.save_notification(record) for record in new_notifications]
    for record in saved_notifications:
        if record.run_id:
            workflow.log_event(
                record.run_id,
                "system",
                "notification_sent",
                {"notification_id": record.notification_id, "target_actor_id": record.target_actor_id, "severity": record.severity},
            )

    dashboard = build_portfolio_dashboard(actor_id, states, events_by_run, evals_by_run)
    health = build_portfolio_health(actor_id, states, events_by_run, evals_by_run)

    digest_title = f"Portfolio Digest {_today_suffix()}"
    existing_digests = workflow.repo.list_portfolio_digests(actor_id, limit=20)
    digest_created = False
    if not any(record.title == digest_title for record in existing_digests):
        digest = build_portfolio_digest(actor_id, dashboard, health, escalations, workflow.repo.list_notifications(target_actor_id=actor_id, limit=50))
        digest.title = digest_title
        workflow.repo.save_portfolio_digest(digest)
        digest_created = True

    benchmark_title = f"Provider Benchmark Snapshot {_today_suffix()}"
    existing_snapshots = workflow.repo.list_benchmark_snapshots(actor_id, limit=20)
    benchmark_exported = False
    if not any(record.title == benchmark_title for record in existing_snapshots):
        snapshot = build_benchmark_snapshot(actor_id, build_provider_benchmark(states))
        snapshot.title = benchmark_title
        workflow.repo.save_benchmark_snapshot(snapshot)
        benchmark_exported = True
    current_digests = workflow.repo.list_portfolio_digests(actor_id, limit=2)
    current_snapshots = workflow.repo.list_benchmark_snapshots(actor_id, limit=2)
    digest_diff = compare_digest_records(current_digests[0], current_digests[1]) if len(current_digests) >= 2 else None
    anomalies = detect_ops_anomalies(
        actor_id,
        digest_diff,
        current_snapshots[0].rows if current_snapshots else [],
        current_snapshots[1].rows if len(current_snapshots) >= 2 else None,
    )
    existing_anomalies = workflow.repo.list_ops_anomalies(actor_id=actor_id, limit=200)
    existing_keys = {(item.title, item.detail, item.status) for item in existing_anomalies if item.status == "pending"}
    for anomaly in anomalies:
        key = (anomaly.title, anomaly.detail, anomaly.status)
        if key in existing_keys:
            continue
        existing_keys.add(key)
        workflow.repo.save_ops_anomaly(anomaly)

    return OpsCycleActorResult(
        actor_id=actor_id,
        notification_count=len(saved_notifications),
        digest_created=digest_created,
        benchmark_exported=benchmark_exported,
        escalation_count=len(escalations),
        open_runs=dashboard.open_runs,
    )


def run_ops_cycle(workflow, actor_id: str | None = None, requested_by: str = "system") -> OpsCycleRecord:
    all_states = workflow.repo.list_runs(limit=500)
    actor_ids = [actor_id] if actor_id else collect_actor_ids(all_states)
    results = [run_actor_ops_cycle(current_actor, workflow) for current_actor in actor_ids]
    return OpsCycleRecord(
        scope="single_actor" if actor_id else "all_actors",
        requested_by=requested_by,
        actor_id=actor_id,
        actor_count=len(actor_ids),
        total_notifications=sum(item.notification_count for item in results),
        digests_created=sum(1 for item in results if item.digest_created),
        benchmarks_exported=sum(1 for item in results if item.benchmark_exported),
        results=results,
    )
