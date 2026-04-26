from __future__ import annotations

import difflib

from dossier_agent.models import MetricDelta, OpsAnomaly, PortfolioDigestDiff, PortfolioDigestRecord, ProviderBenchmarkRow


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def compare_digest_records(current: PortfolioDigestRecord, previous: PortfolioDigestRecord) -> PortfolioDigestDiff:
    metrics: list[MetricDelta] = []
    tracked_metrics = [
        "completion_rate",
        "open_runs",
        "overdue_open_runs",
        "escalation_count",
        "notification_count",
        "audit_coverage_rate",
        "avg_provider_call_ms",
        "unstable_run_count",
        "fallback_heavy_runs",
    ]
    for name in tracked_metrics:
        current_value = _to_float(current.summary.get(name, 0.0))
        previous_value = _to_float(previous.summary.get(name, 0.0))
        delta = round(current_value - previous_value, 2)
        direction = "flat"
        if delta > 0:
            direction = "up"
        elif delta < 0:
            direction = "down"
        metrics.append(
            MetricDelta(
                metric=name,
                current_value=current_value,
                previous_value=previous_value,
                delta=delta,
                direction=direction,
            )
        )

    markdown_diff = "\n".join(
        difflib.unified_diff(
            previous.markdown.splitlines(),
            current.markdown.splitlines(),
            fromfile=previous.title,
            tofile=current.title,
            lineterm="",
        )
    )
    return PortfolioDigestDiff(
        actor_id=current.actor_id,
        current_digest_id=current.digest_id,
        previous_digest_id=previous.digest_id,
        metrics=metrics,
        markdown_diff=markdown_diff,
    )


def detect_ops_anomalies(
    actor_id: str,
    digest_diff: PortfolioDigestDiff | None,
    current_benchmarks: list[ProviderBenchmarkRow],
    previous_benchmarks: list[ProviderBenchmarkRow] | None = None,
) -> list[OpsAnomaly]:
    anomalies: list[OpsAnomaly] = []

    if digest_diff is not None:
        for metric in digest_diff.metrics:
            if metric.metric == "overdue_open_runs" and metric.delta > 0:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="critical" if metric.delta >= 2 else "warning",
                        category="queue_health",
                        title="Overdue runs increased",
                        detail=f"Overdue open runs rose from {metric.previous_value} to {metric.current_value}.",
                        metric=metric.metric,
                        current_value=metric.current_value,
                        previous_value=metric.previous_value,
                    )
                )
            elif metric.metric == "completion_rate" and metric.delta <= -5:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="warning",
                        category="throughput",
                        title="Completion rate dropped",
                        detail=f"Completion rate fell from {metric.previous_value}% to {metric.current_value}%.",
                        metric=metric.metric,
                        current_value=metric.current_value,
                        previous_value=metric.previous_value,
                    )
                )
            elif metric.metric == "audit_coverage_rate" and metric.delta <= -10:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="warning",
                        category="audit",
                        title="Audit coverage declined",
                        detail=f"Audit coverage fell from {metric.previous_value}% to {metric.current_value}%.",
                        metric=metric.metric,
                        current_value=metric.current_value,
                        previous_value=metric.previous_value,
                    )
                )
            elif metric.metric == "avg_provider_call_ms" and metric.delta >= 1500:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="warning",
                        category="provider_latency",
                        title="Provider latency increased",
                        detail=f"Average provider call latency rose from {metric.previous_value} ms to {metric.current_value} ms.",
                        metric=metric.metric,
                        current_value=metric.current_value,
                        previous_value=metric.previous_value,
                    )
                )
            elif metric.metric == "unstable_run_count" and metric.delta > 0:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="critical" if metric.delta >= 2 else "warning",
                        category="provider_stability",
                        title="Unstable runs increased",
                        detail=f"Unstable runs rose from {metric.previous_value} to {metric.current_value}.",
                        metric=metric.metric,
                        current_value=metric.current_value,
                        previous_value=metric.previous_value,
                    )
                )

    if previous_benchmarks:
        previous_map = {row.provider_key: row for row in previous_benchmarks}
        for current in current_benchmarks:
            previous = previous_map.get(current.provider_key)
            if previous is None:
                continue
            if current.avg_fallback_rate - previous.avg_fallback_rate >= 10:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="warning",
                        category="provider_regression",
                        title=f"Fallback rate worsened for {current.provider_model}",
                        detail=(
                            f"Fallback rate for {current.provider_model}/{current.provider_profile} rose "
                            f"from {previous.avg_fallback_rate}% to {current.avg_fallback_rate}%."
                        ),
                        metric="avg_fallback_rate",
                        current_value=current.avg_fallback_rate,
                        previous_value=previous.avg_fallback_rate,
                    )
                )
            if current.avg_completed_call_ms - previous.avg_completed_call_ms >= 1500:
                anomalies.append(
                    OpsAnomaly(
                        actor_id=actor_id,
                        severity="warning",
                        category="provider_regression",
                        title=f"Latency worsened for {current.provider_model}",
                        detail=(
                            f"Average call latency for {current.provider_model}/{current.provider_profile} rose "
                            f"from {previous.avg_completed_call_ms} ms to {current.avg_completed_call_ms} ms."
                        ),
                        metric="avg_completed_call_ms",
                        current_value=current.avg_completed_call_ms,
                        previous_value=previous.avg_completed_call_ms,
                    )
                )

    return anomalies
