from __future__ import annotations

from dossier_agent.models import NotificationRecord, PortfolioDashboard, PortfolioDigestRecord, PortfolioHealthSummary, QueueEscalation


def build_portfolio_digest(
    actor_id: str,
    dashboard: PortfolioDashboard,
    health: PortfolioHealthSummary,
    escalations: list[QueueEscalation],
    notifications: list[NotificationRecord],
) -> PortfolioDigestRecord:
    lines = [
        f"# Portfolio Digest for {actor_id}",
        "",
        f"Generated from {dashboard.total_runs} run(s), with {dashboard.completed_runs} completed and {dashboard.open_runs} still open.",
        "",
        "## Portfolio Metrics",
        "",
        f"- Completion rate: {dashboard.completion_rate}%",
        f"- Avg completion time: {dashboard.avg_completion_hours}h",
        f"- Avg conflicts per run: {dashboard.avg_conflicts_per_run}",
        f"- Eval coverage: {dashboard.eval_coverage_rate}%",
        f"- Citation clean rate: {dashboard.citation_clean_rate}%",
        "",
        "## Health Risks",
        "",
    ]
    for risk in health.top_risks:
        lines.append(f"- {risk}")

    lines.extend(["", "## Escalations", ""])
    if not escalations:
        lines.append("- No active escalations.")
    else:
        for item in escalations[:5]:
            lines.append(
                f"- [{item.severity}] {item.question} | target={item.target} | "
                f"overdue_by={item.overdue_by_hours}h | {item.reason}"
            )

    lines.extend(["", "## Notification Log", ""])
    if not notifications:
        lines.append("- No notifications recorded yet.")
    else:
        for record in notifications[:5]:
            lines.append(
                f"- {record.title} | status={record.status} | target={record.target_actor_id} | created={record.created_at.isoformat()}"
            )

    lines.extend(["", "## Exemplars", ""])
    if not dashboard.exemplar_runs:
        lines.append("- No exemplar runs yet.")
    else:
        for exemplar in dashboard.exemplar_runs[:3]:
            lines.append(f"- {exemplar.label}: {exemplar.question} | {exemplar.reason}")

    markdown = "\n".join(lines).strip() + "\n"
    return PortfolioDigestRecord(
        actor_id=actor_id,
        title=f"Portfolio Digest {dashboard.generated_at.date().isoformat()}",
        markdown=markdown,
        summary={
            "completion_rate": dashboard.completion_rate,
            "open_runs": dashboard.open_runs,
            "overdue_open_runs": health.overdue_open_runs,
            "escalation_count": len(escalations),
            "notification_count": len(notifications),
            "audit_coverage_rate": health.audit_coverage_rate,
            "avg_provider_call_ms": health.avg_provider_call_ms,
            "unstable_run_count": health.unstable_run_count,
            "fallback_heavy_runs": health.fallback_heavy_runs,
        },
    )
