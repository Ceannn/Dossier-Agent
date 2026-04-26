from __future__ import annotations

from dossier_agent.models import (
    ActorScorecard,
    BenchmarkSnapshotDiff,
    BenchmarkSnapshotRecord,
    BenchmarkNarrativeSummary,
    MetricDelta,
    OpsAnomaly,
    OpsCycleRecord,
    PortfolioDigestRecord,
    PortfolioHealthSummary,
    PortfolioTrendExport,
    ProviderBenchmarkDiffRow,
    ProviderBenchmarkRow,
    TrendPoint,
    WeeklyOpsReport,
    WeeklyOpsReportRecord,
)


def _float(summary: dict, key: str) -> float:
    try:
        return float(summary.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def build_portfolio_trend_export(actor_id: str, digests: list[PortfolioDigestRecord]) -> PortfolioTrendExport:
    ordered = list(reversed(digests))
    points = [
        TrendPoint(
            label=digest.title,
            created_at=digest.created_at,
            completion_rate=_float(digest.summary, "completion_rate"),
            open_runs=_float(digest.summary, "open_runs"),
            overdue_open_runs=_float(digest.summary, "overdue_open_runs"),
            audit_coverage_rate=_float(digest.summary, "audit_coverage_rate"),
            avg_provider_call_ms=_float(digest.summary, "avg_provider_call_ms"),
            unstable_run_count=_float(digest.summary, "unstable_run_count"),
        )
        for digest in ordered
    ]
    markdown_lines = [
        f"# Portfolio Trend Export for {actor_id}",
        "",
        "| Label | Completion % | Open | Overdue Open | Audit % | Avg Provider ms | Unstable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    csv_lines = ["label,created_at,completion_rate,open_runs,overdue_open_runs,audit_coverage_rate,avg_provider_call_ms,unstable_run_count"]
    for point in points:
        markdown_lines.append(
            f"| {point.label} | {point.completion_rate} | {point.open_runs} | {point.overdue_open_runs} | "
            f"{point.audit_coverage_rate} | {point.avg_provider_call_ms} | {point.unstable_run_count} |"
        )
        csv_lines.append(
            f"{point.label},{point.created_at.isoformat()},{point.completion_rate},{point.open_runs},"
            f"{point.overdue_open_runs},{point.audit_coverage_rate},{point.avg_provider_call_ms},{point.unstable_run_count}"
        )
    return PortfolioTrendExport(
        actor_id=actor_id,
        digest_points=points,
        markdown="\n".join(markdown_lines).strip() + "\n",
        csv="\n".join(csv_lines).strip() + "\n",
    )


def compare_benchmark_snapshots(actor_id: str, current: BenchmarkSnapshotRecord, previous: BenchmarkSnapshotRecord) -> BenchmarkSnapshotDiff:
    previous_map = {row.provider_key: row for row in previous.rows}
    rows: list[ProviderBenchmarkDiffRow] = []
    markdown_lines = [
        f"# Provider Benchmark Diff for {actor_id}",
        "",
        "| Provider | Profile | Completion Δ | Avg Call Δ | Fallback Δ | Error Δ | Unstable Δ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for current_row in current.rows:
        previous_row = previous_map.get(current_row.provider_key)
        if previous_row is None:
            continue
        metrics = []
        for name, curr, prev in [
            ("completion_rate", current_row.completion_rate, previous_row.completion_rate),
            ("avg_completed_call_ms", current_row.avg_completed_call_ms, previous_row.avg_completed_call_ms),
            ("avg_fallback_rate", current_row.avg_fallback_rate, previous_row.avg_fallback_rate),
            ("avg_error_rate", current_row.avg_error_rate, previous_row.avg_error_rate),
            ("unstable_run_count", float(current_row.unstable_run_count), float(previous_row.unstable_run_count)),
        ]:
            delta = round(curr - prev, 2)
            direction = "flat"
            if delta > 0:
                direction = "up"
            elif delta < 0:
                direction = "down"
            metrics.append(
                MetricDelta(
                    metric=name,
                    current_value=float(curr),
                    previous_value=float(prev),
                    delta=delta,
                    direction=direction,
                )
            )
        rows.append(
            ProviderBenchmarkDiffRow(
                provider_key=current_row.provider_key,
                provider_model=current_row.provider_model,
                provider_profile=current_row.provider_profile,
                metrics=metrics,
            )
        )
        markdown_lines.append(
            f"| {current_row.provider_model} | {current_row.provider_profile} | "
            f"{metrics[0].delta} | {metrics[1].delta} | {metrics[2].delta} | {metrics[3].delta} | {metrics[4].delta} |"
        )

    return BenchmarkSnapshotDiff(
        actor_id=actor_id,
        current_snapshot_id=current.snapshot_id,
        previous_snapshot_id=previous.snapshot_id,
        rows=rows,
        markdown="\n".join(markdown_lines).strip() + "\n",
    )


def build_weekly_ops_report(
    actor_id: str,
    health: PortfolioHealthSummary,
    trend_export: PortfolioTrendExport,
    benchmark_diff: BenchmarkSnapshotDiff | None,
    anomalies: list[OpsAnomaly],
    ops_history: list[OpsCycleRecord],
) -> WeeklyOpsReport:
    lines = [
        f"# Weekly Ops Report for {actor_id}",
        "",
        "## Health Summary",
        "",
        f"- Overdue open runs: {health.overdue_open_runs}",
        f"- Audit coverage: {health.audit_coverage_rate}%",
        f"- Avg provider call: {health.avg_provider_call_ms} ms",
        f"- Unstable runs: {health.unstable_run_count}",
        "",
        "## Top Risks",
        "",
    ]
    for risk in health.top_risks[:5]:
        lines.append(f"- {risk}")
    lines.extend(["", "## Trend Snapshot", ""])
    if trend_export.digest_points:
        latest = trend_export.digest_points[-1]
        lines.append(
            f"- Latest completion rate: {latest.completion_rate}% | open runs: {latest.open_runs} | "
            f"overdue open runs: {latest.overdue_open_runs}"
        )
    else:
        lines.append("- No digest trend points available.")
    lines.extend(["", "## Benchmark Diff", ""])
    if benchmark_diff is None or not benchmark_diff.rows:
        lines.append("- No benchmark diff available.")
    else:
        for row in benchmark_diff.rows[:3]:
            lines.append(
                f"- {row.provider_model}/{row.provider_profile}: "
                + ", ".join(f"{metric.metric}={metric.delta}" for metric in row.metrics[:3])
            )
    lines.extend(["", "## Active Anomalies", ""])
    active = [item for item in anomalies if item.status != "resolved"]
    if not active:
        lines.append("- No active anomalies.")
    else:
        for item in active[:5]:
            lines.append(f"- [{item.severity}] {item.title}: {item.detail}")
    lines.extend(["", "## Ops Activity", ""])
    if not ops_history:
        lines.append("- No ops cycles recorded.")
    else:
        latest_cycle = ops_history[0]
        lines.append(
            f"- Latest cycle scope={latest_cycle.scope}, notifications={latest_cycle.total_notifications}, "
            f"digests={latest_cycle.digests_created}, benchmarks={latest_cycle.benchmarks_exported}"
        )

    return WeeklyOpsReport(
        actor_id=actor_id,
        markdown="\n".join(lines).strip() + "\n",
        summary={
            "overdue_open_runs": health.overdue_open_runs,
            "audit_coverage_rate": health.audit_coverage_rate,
            "unstable_run_count": health.unstable_run_count,
            "active_anomaly_count": len(active),
            "ops_cycle_count": len(ops_history),
        },
    )


def build_weekly_ops_report_record(actor_id: str, report: WeeklyOpsReport) -> WeeklyOpsReportRecord:
    return WeeklyOpsReportRecord(
        actor_id=actor_id,
        title=f"Weekly Ops Report {report.generated_at.date().isoformat()}",
        markdown=report.markdown,
        summary=report.summary,
    )


def build_actor_scorecards(states, events_by_run: dict, evals_by_run: dict) -> list[ActorScorecard]:
    actor_ids = sorted(
        {
            actor_id
            for state in states
            for actor_id in (state.owner_id, state.reviewer_id)
            if actor_id
        }
    )
    scorecards: list[ActorScorecard] = []
    for actor_id in actor_ids:
        owned = [state for state in states if state.owner_id == actor_id]
        reviewed = [state for state in states if state.reviewer_id == actor_id]
        completed = [state for state in owned if state.status == "completed"]
        owner_waits = []
        reviewer_waits = []
        return_count = 0
        overdue_open = 0
        audited = 0
        for state in owned + reviewed:
            summary_events = events_by_run.get(state.run_id, [])
            from dossier_agent.services.ops import summarize_run_lifecycle, is_overdue
            lifecycle = summarize_run_lifecycle(state, summary_events)
            if state.owner_id == actor_id:
                owner_waits.append(lifecycle.owner_wait_hours)
                return_count += lifecycle.return_count
            if state.reviewer_id == actor_id:
                reviewer_waits.append(lifecycle.reviewer_wait_hours)
            if is_overdue(state) and state.status not in {"completed", "failed"}:
                overdue_open += 1
            eval_types = {record.eval_type for record in evals_by_run.get(state.run_id, [])}
            if {"p1_alignment", "p1_source_reliability", "p1_temporal_consistency"} <= eval_types:
                audited += 1
        role_mix = []
        if owned:
            role_mix.append("owner")
        if reviewed:
            role_mix.append("reviewer")
        total_runs = len({state.run_id for state in owned + reviewed})
        scorecards.append(
            ActorScorecard(
                actor_id=actor_id,
                role_mix=role_mix,
                total_runs=total_runs,
                completed_runs=len(completed),
                completion_rate=round((len(completed) / len(owned)) * 100.0, 2) if owned else 0.0,
                avg_owner_wait_hours=round(sum(owner_waits) / len(owner_waits), 2) if owner_waits else 0.0,
                avg_reviewer_wait_hours=round(sum(reviewer_waits) / len(reviewer_waits), 2) if reviewer_waits else 0.0,
                return_count=return_count,
                overdue_open_runs=overdue_open,
                audit_coverage_rate=round((audited / total_runs) * 100.0, 2) if total_runs else 0.0,
            )
        )
    return scorecards


def build_benchmark_narrative_summary(actor_id: str, rows: list[ProviderBenchmarkRow], diff: BenchmarkSnapshotDiff | None) -> BenchmarkNarrativeSummary:
    if not rows:
        return BenchmarkNarrativeSummary(actor_id=actor_id, headline="No benchmark data yet.")
    best = max(rows, key=lambda row: (row.completion_rate, -row.avg_completed_call_ms))
    narratives = [
        f"Best current provider profile is {best.provider_model}/{best.provider_profile} with completion {best.completion_rate}% and avg call {best.avg_completed_call_ms} ms."
    ]
    if diff and diff.rows:
        for row in diff.rows[:3]:
            interesting = [metric for metric in row.metrics if metric.metric in {"avg_completed_call_ms", "avg_fallback_rate", "completion_rate"}]
            if interesting:
                narratives.append(
                    f"{row.provider_model}/{row.provider_profile} changed: "
                    + ", ".join(f"{metric.metric} {metric.delta}" for metric in interesting)
                )
    headline = narratives[0]
    markdown = "\n".join([f"# Benchmark Narrative for {actor_id}", ""] + [f"- {item}" for item in narratives]) + "\n"
    return BenchmarkNarrativeSummary(actor_id=actor_id, headline=headline, narratives=narratives, markdown=markdown)
