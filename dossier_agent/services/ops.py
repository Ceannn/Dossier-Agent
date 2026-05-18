from __future__ import annotations

from collections import Counter, defaultdict

from dossier_agent.models import EvalRecord, ExemplarRun, PortfolioDashboard, PortfolioHealthSummary, ProviderBenchmarkRow, QueueAnalytics, QueueEscalation, ReviewerLoad, RunEvent, RunLifecycleSummary, RunState, SLAPolicySummary, utcnow
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.policy import rule_for_priority, rule_for_priority_from_summary


def _hours_between(start, end) -> float:
    return max((end - start).total_seconds() / 3600.0, 0.0)


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def is_overdue(state: RunState, now=None) -> bool:
    current = now or utcnow()
    return bool(state.due_at and state.review_stage != "completed" and state.status != "failed" and current > state.due_at)


def is_due_soon(state: RunState, now=None, hours: int = 24) -> bool:
    current = now or utcnow()
    if state.due_at is None or state.review_stage == "completed" or state.status == "failed":
        return False
    remaining = (state.due_at - current).total_seconds() / 3600.0
    return 0.0 <= remaining <= hours


def age_hours(state: RunState, now=None) -> float:
    current = now or utcnow()
    return round(_hours_between(state.created_at, current), 2)


def summarize_run_lifecycle(state: RunState, events: list[RunEvent], now=None) -> RunLifecycleSummary:
    current = now or utcnow()
    owner_wait_started_at = None
    reviewer_wait_started_at = None
    owner_wait_hours = 0.0
    reviewer_wait_hours = 0.0
    owner_review_rounds = 0
    return_count = 0
    latest_submission_note = None
    latest_decision_note = None

    for event in events:
        if event.event_type == "owner_review_requested":
            owner_wait_started_at = event.created_at
        elif event.event_type == "owner_review_submitted":
            owner_review_rounds += 1
            latest_submission_note = (event.payload or {}).get("submission_note") or latest_submission_note
            if owner_wait_started_at is not None:
                owner_wait_hours += _hours_between(owner_wait_started_at, event.created_at)
                owner_wait_started_at = None
            reviewer_wait_started_at = event.created_at
        elif event.event_type == "reviewer_rejected":
            return_count += 1
            latest_decision_note = (event.payload or {}).get("decision_note") or latest_decision_note
            if reviewer_wait_started_at is not None:
                reviewer_wait_hours += _hours_between(reviewer_wait_started_at, event.created_at)
                reviewer_wait_started_at = None
            owner_wait_started_at = event.created_at
        elif event.event_type == "reviewer_approved":
            latest_decision_note = (event.payload or {}).get("decision_note") or latest_decision_note
            if reviewer_wait_started_at is not None:
                reviewer_wait_hours += _hours_between(reviewer_wait_started_at, event.created_at)
                reviewer_wait_started_at = None

    if state.review_stage in {"awaiting_owner_review", "reviewer_rejected"}:
        anchor = owner_wait_started_at or state.updated_at
        owner_wait_hours += _hours_between(anchor, current)
    elif state.review_stage == "awaiting_reviewer_approval":
        anchor = reviewer_wait_started_at or state.submitted_for_review_at or state.updated_at
        reviewer_wait_hours += _hours_between(anchor, current)

    if state.review_stage in {"awaiting_owner_review", "reviewer_rejected"}:
        current_blocker = "owner"
    elif state.review_stage == "awaiting_reviewer_approval":
        current_blocker = "reviewer"
    elif state.review_stage == "reviewer_approved":
        current_blocker = "system_generation"
    elif state.review_stage == "completed":
        current_blocker = "none"
    elif state.status == "failed":
        current_blocker = "system_failure"
    else:
        current_blocker = "system"

    return RunLifecycleSummary(
        run_id=state.run_id,
        priority=state.priority,
        due_at=state.due_at,
        overdue=is_overdue(state, current),
        age_hours=age_hours(state, current),
        total_completion_hours=round(_hours_between(state.created_at, state.completed_at), 2) if state.completed_at else None,
        owner_review_rounds=owner_review_rounds,
        return_count=return_count,
        owner_wait_hours=round(owner_wait_hours, 2),
        reviewer_wait_hours=round(reviewer_wait_hours, 2),
        current_blocker=current_blocker,
        latest_submission_note=latest_submission_note or state.owner_submission_note,
        latest_decision_note=latest_decision_note or state.reviewer_decision_note,
    )


def build_queue_analytics(actor_id: str, states: list[RunState], events_by_run: dict[str, list[RunEvent]], now=None) -> QueueAnalytics:
    current = now or utcnow()
    stage_counts = Counter(state.review_stage for state in states)
    priority_counts = Counter(state.priority for state in states)
    reviewer_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"pending_reviews": 0, "overdue_reviews": 0, "completed_runs": 0})

    owner_review_hours: list[float] = []
    reviewer_review_hours: list[float] = []
    completion_hours: list[float] = []
    oldest_open: tuple[str | None, float | None] = (None, None)

    for state in states:
        summary = summarize_run_lifecycle(state, events_by_run.get(state.run_id, []), now=current)
        if summary.owner_review_rounds > 0 or summary.owner_wait_hours > 0:
            owner_review_hours.append(summary.owner_wait_hours)
        if summary.reviewer_wait_hours > 0 or state.review_stage in {"awaiting_reviewer_approval", "reviewer_approved", "completed"}:
            reviewer_review_hours.append(summary.reviewer_wait_hours)
        if summary.total_completion_hours is not None:
            completion_hours.append(summary.total_completion_hours)

        if state.review_stage != "completed" and state.status != "failed":
            run_age = age_hours(state, current)
            if oldest_open[1] is None or run_age > oldest_open[1]:
                oldest_open = (state.run_id, run_age)

        reviewer_id = state.reviewer_id or "unassigned"
        if state.review_stage == "awaiting_reviewer_approval":
            reviewer_stats[reviewer_id]["pending_reviews"] += 1
        if state.review_stage == "completed":
            reviewer_stats[reviewer_id]["completed_runs"] += 1
        if reviewer_id and is_overdue(state, current):
            reviewer_stats[reviewer_id]["overdue_reviews"] += 1

    open_states = [state for state in states if state.review_stage != "completed" and state.status != "failed"]
    bottleneck_candidates = {
        stage: count
        for stage, count in stage_counts.items()
        if stage in {"awaiting_owner_review", "awaiting_reviewer_approval", "reviewer_rejected", "reviewer_approved"}
    }
    bottleneck_stage = max(bottleneck_candidates, key=bottleneck_candidates.get, default="none")

    reviewer_load = [
        ReviewerLoad(reviewer_id=reviewer_id, **metrics)
        for reviewer_id, metrics in sorted(
            reviewer_stats.items(),
            key=lambda item: (-item[1]["pending_reviews"], -item[1]["overdue_reviews"], item[0]),
        )
    ]

    return QueueAnalytics(
        actor_id=actor_id,
        snapshot_at=current,
        total_runs=len(states),
        open_runs=len(open_states),
        completed_runs=stage_counts.get("completed", 0),
        overdue_runs=sum(1 for state in states if is_overdue(state, current)),
        due_soon_runs=sum(1 for state in states if is_due_soon(state, current)),
        urgent_runs=sum(1 for state in states if state.priority == "urgent"),
        needs_my_action=sum(1 for state in states if state.owner_id == actor_id and state.review_stage == "awaiting_owner_review"),
        needs_my_review=sum(1 for state in states if state.reviewer_id == actor_id and state.review_stage == "awaiting_reviewer_approval"),
        returned_to_me=sum(1 for state in states if state.owner_id == actor_id and state.review_stage == "reviewer_rejected"),
        avg_owner_review_hours=_average(owner_review_hours),
        avg_reviewer_review_hours=_average(reviewer_review_hours),
        avg_completion_hours=_average(completion_hours),
        bottleneck_stage=bottleneck_stage,
        stage_counts=dict(stage_counts),
        priority_counts=dict(priority_counts),
        oldest_open_run_id=oldest_open[0],
        oldest_open_run_age_hours=round(oldest_open[1], 2) if oldest_open[1] is not None else None,
        reviewer_load=reviewer_load,
    )


def _round_metric(value: float) -> float:
    return round(value, 2)


def _build_exemplar(state: RunState, summary: RunLifecycleSummary, eval_records: list[EvalRecord]) -> ExemplarRun | None:
    eval_types = [record.eval_type for record in eval_records]
    if state.review_stage in {"awaiting_owner_review", "awaiting_reviewer_approval", "reviewer_rejected"} and summary.overdue:
        label = "attention_needed"
        reason = f"Run is overdue and currently blocked on {summary.current_blocker}."
    elif state.status == "completed" and summary.return_count > 0:
        label = "recovered_after_pushback"
        reason = f"Run recovered after {summary.return_count} reviewer return cycle(s) and still completed."
    elif state.status == "completed" and len(state.conflicts) >= 2:
        label = "heavy_conflict_resolved"
        reason = f"Run resolved {len(state.conflicts)} conflicts and still shipped a final memo."
    elif state.status == "completed" and len(set(eval_types)) >= 3:
        label = "well_audited_memo"
        reason = "Run completed with alignment, reliability, and temporal eval coverage."
    elif state.status == "completed" and state.priority == "urgent":
        label = "urgent_decision_closed"
        reason = "Urgent run completed with a final memo and citation-clean export."
    else:
        return None

    return ExemplarRun(
        run_id=state.run_id,
        question=state.question,
        label=label,
        reason=reason,
        review_stage=state.review_stage,
        status=state.status,
        priority=state.priority,
        overdue=summary.overdue,
        evidence_count=len(state.evidence_items),
        conflict_count=len(state.conflicts),
        eval_types=eval_types,
        completion_hours=summary.total_completion_hours,
        return_count=summary.return_count,
        current_blocker=summary.current_blocker,
    )


def _exemplar_rank(exemplar: ExemplarRun) -> tuple:
    label_priority = {
        "attention_needed": 0,
        "recovered_after_pushback": 1,
        "heavy_conflict_resolved": 2,
        "well_audited_memo": 3,
        "urgent_decision_closed": 4,
    }
    return (
        label_priority.get(exemplar.label, 99),
        0 if exemplar.overdue else 1,
        -(exemplar.conflict_count),
        -(exemplar.return_count),
        exemplar.completion_hours if exemplar.completion_hours is not None else 999999.0,
    )


def build_portfolio_dashboard(
    actor_id: str,
    states: list[RunState],
    events_by_run: dict[str, list[RunEvent]],
    evals_by_run: dict[str, list[EvalRecord]],
    now=None,
) -> PortfolioDashboard:
    current = now or utcnow()
    summaries = {
        state.run_id: summarize_run_lifecycle(state, events_by_run.get(state.run_id, []), now=current)
        for state in states
    }
    completed_states = [state for state in states if state.status == "completed"]
    failed_states = [state for state in states if state.status == "failed"]
    open_states = [state for state in states if state.status not in {"completed", "failed"}]

    completion_hours = [
        summaries[state.run_id].total_completion_hours
        for state in completed_states
        if summaries[state.run_id].total_completion_hours is not None
    ]
    completed_with_evals = [
        state for state in completed_states if evals_by_run.get(state.run_id)
    ]
    fully_audited_runs = [
        state
        for state in completed_states
        if {
            "p1_alignment",
            "p1_source_reliability",
            "p1_temporal_consistency",
        }.issubset({record.eval_type for record in evals_by_run.get(state.run_id, [])})
    ]
    urgent_runs = [state for state in states if state.priority == "urgent"]
    urgent_completed = [state for state in urgent_runs if state.status == "completed"]
    exemplars = [
        exemplar
        for state in states
        if (exemplar := _build_exemplar(state, summaries[state.run_id], evals_by_run.get(state.run_id, []))) is not None
    ]
    exemplars.sort(key=_exemplar_rank)

    return PortfolioDashboard(
        actor_id=actor_id,
        generated_at=current,
        total_runs=len(states),
        completed_runs=len(completed_states),
        open_runs=len(open_states),
        failed_runs=len(failed_states),
        completion_rate=_round_metric((len(completed_states) / len(states)) * 100.0) if states else 0.0,
        avg_completion_hours=_round_metric(sum(completion_hours) / len(completion_hours)) if completion_hours else 0.0,
        avg_evidence_per_run=_round_metric(sum(len(state.evidence_items) for state in states) / len(states)) if states else 0.0,
        avg_conflicts_per_run=_round_metric(sum(len(state.conflicts) for state in states) / len(states)) if states else 0.0,
        avg_returns_per_completed_run=_round_metric(
            sum(summaries[state.run_id].return_count for state in completed_states) / len(completed_states)
        )
        if completed_states
        else 0.0,
        urgent_completion_rate=_round_metric((len(urgent_completed) / len(urgent_runs)) * 100.0) if urgent_runs else 0.0,
        eval_coverage_rate=_round_metric((len(completed_with_evals) / len(completed_states)) * 100.0) if completed_states else 0.0,
        fully_audited_run_count=len(fully_audited_runs),
        citation_clean_rate=_round_metric(
            (len([state for state in completed_states if len(state.citation_issues) == 0]) / len(completed_states)) * 100.0
        )
        if completed_states
        else 0.0,
        stage_mix=dict(Counter(state.review_stage for state in states)),
        priority_mix=dict(Counter(state.priority for state in states)),
        exemplar_runs=exemplars[:5],
    )


def build_portfolio_health(
    actor_id: str,
    states: list[RunState],
    events_by_run: dict[str, list[RunEvent]],
    evals_by_run: dict[str, list[EvalRecord]],
    now=None,
) -> PortfolioHealthSummary:
    current = now or utcnow()
    summaries = {
        state.run_id: summarize_run_lifecycle(state, events_by_run.get(state.run_id, []), now=current)
        for state in states
    }
    completed_states = [state for state in states if state.status == "completed"]
    trace_summaries = {state.run_id: summarize_trace(state.llm_trace) for state in states}
    provider_durations = [
        trace_summary["avg_duration_ms"]
        for trace_summary in trace_summaries.values()
        if trace_summary["completed_calls"] > 0
    ]
    provider_cache_hits = sum(trace_summary.get("provider_cache_hits", 0) for trace_summary in trace_summaries.values())
    provider_cache_misses = sum(trace_summary.get("provider_cache_misses", 0) for trace_summary in trace_summaries.values())
    total_provider_tokens = sum(trace_summary.get("total_tokens", 0) for trace_summary in trace_summaries.values())
    estimated_costs = [
        trace_summary.get("estimated_cost_usd")
        for trace_summary in trace_summaries.values()
        if trace_summary.get("estimated_cost_usd") is not None
    ]
    returned_run_count = sum(1 for summary in summaries.values() if summary.return_count > 0)
    completed_without_evals = sum(1 for state in completed_states if not evals_by_run.get(state.run_id))
    fully_audited_runs = sum(
        1
        for state in completed_states
        if {
            "p1_alignment",
            "p1_source_reliability",
            "p1_temporal_consistency",
        }.issubset({record.eval_type for record in evals_by_run.get(state.run_id, [])})
    )
    fallback_heavy_runs = sum(1 for trace_summary in trace_summaries.values() if trace_summary["fallback_rate"] >= 30.0)
    unstable_run_count = sum(1 for trace_summary in trace_summaries.values() if trace_summary["health"] == "unstable")
    owner_waits = [summary.owner_wait_hours for summary in summaries.values()]
    reviewer_waits = [summary.reviewer_wait_hours for summary in summaries.values()]

    top_risks: list[str] = []
    overdue_open_runs = sum(1 for state in states if is_overdue(state, current))
    if overdue_open_runs:
        top_risks.append(f"{overdue_open_runs} open run(s) are overdue.")
    if unstable_run_count:
        top_risks.append(f"{unstable_run_count} run(s) show unstable provider behavior.")
    if completed_without_evals:
        top_risks.append(f"{completed_without_evals} completed run(s) are missing eval coverage.")
    if returned_run_count:
        top_risks.append(f"{returned_run_count} run(s) required reviewer pushback and resubmission.")
    if not top_risks:
        top_risks.append("No immediate portfolio health risks detected.")

    return PortfolioHealthSummary(
        actor_id=actor_id,
        generated_at=current,
        overdue_open_runs=overdue_open_runs,
        returned_run_count=returned_run_count,
        completed_without_evals=completed_without_evals,
        fully_audited_runs=fully_audited_runs,
        fallback_heavy_runs=fallback_heavy_runs,
        unstable_run_count=unstable_run_count,
        avg_provider_call_ms=_round_metric(sum(provider_durations) / len(provider_durations)) if provider_durations else 0.0,
        provider_cache_hit_rate=_round_metric((provider_cache_hits / (provider_cache_hits + provider_cache_misses)) * 100.0)
        if provider_cache_hits + provider_cache_misses
        else 0.0,
        total_provider_tokens=total_provider_tokens,
        estimated_provider_cost_usd=round(sum(float(cost) for cost in estimated_costs), 8) if estimated_costs else None,
        avg_owner_wait_hours=_round_metric(sum(owner_waits) / len(owner_waits)) if owner_waits else 0.0,
        avg_reviewer_wait_hours=_round_metric(sum(reviewer_waits) / len(reviewer_waits)) if reviewer_waits else 0.0,
        review_rework_rate=_round_metric((returned_run_count / len(completed_states)) * 100.0) if completed_states else 0.0,
        audit_coverage_rate=_round_metric((fully_audited_runs / len(completed_states)) * 100.0) if completed_states else 0.0,
        top_risks=top_risks,
    )


def build_queue_escalations(
    states: list[RunState],
    events_by_run: dict[str, list[RunEvent]],
    now=None,
    policy_summary: SLAPolicySummary | None = None,
) -> list[QueueEscalation]:
    current = now or utcnow()
    escalations: list[QueueEscalation] = []
    for state in states:
        if state.status in {"completed", "failed"}:
            continue
        summary = summarize_run_lifecycle(state, events_by_run.get(state.run_id, []), now=current)
        overdue_by_hours = 0.0
        if state.due_at and current > state.due_at:
            overdue_by_hours = round(_hours_between(state.due_at, current), 2)
        rule = rule_for_priority_from_summary(policy_summary, state.priority) if policy_summary else rule_for_priority(state.priority)

        if summary.overdue:
            severity = "critical" if overdue_by_hours >= rule.overdue_critical_hours else "warning"
            escalations.append(
                QueueEscalation(
                    run_id=state.run_id,
                    question=state.question,
                    severity=severity,
                    target=summary.current_blocker if summary.current_blocker in {"owner", "reviewer", "system"} else "system",
                    reason=f"Run is overdue by {overdue_by_hours}h while blocked on {summary.current_blocker}.",
                    review_stage=state.review_stage,
                    priority=state.priority,
                    overdue_by_hours=overdue_by_hours,
                    blocker_age_hours=summary.owner_wait_hours if summary.current_blocker == "owner" else summary.reviewer_wait_hours,
                    owner_id=state.owner_id,
                    reviewer_id=state.reviewer_id,
                )
            )
        elif summary.current_blocker == "reviewer" and summary.reviewer_wait_hours >= rule.reviewer_wait_hours:
            escalations.append(
                QueueEscalation(
                    run_id=state.run_id,
                    question=state.question,
                    severity="warning",
                    target="reviewer",
                    reason=f"Reviewer queue delay has reached {summary.reviewer_wait_hours}h against SLA {rule.reviewer_wait_hours}h.",
                    review_stage=state.review_stage,
                    priority=state.priority,
                    overdue_by_hours=0.0,
                    blocker_age_hours=summary.reviewer_wait_hours,
                    owner_id=state.owner_id,
                    reviewer_id=state.reviewer_id,
                )
            )
        elif summary.current_blocker == "owner" and summary.owner_wait_hours >= rule.owner_wait_hours:
            escalations.append(
                QueueEscalation(
                    run_id=state.run_id,
                    question=state.question,
                    severity="warning",
                    target="owner",
                    reason=f"Owner has not acted for {summary.owner_wait_hours}h against SLA {rule.owner_wait_hours}h.",
                    review_stage=state.review_stage,
                    priority=state.priority,
                    overdue_by_hours=0.0,
                    blocker_age_hours=summary.owner_wait_hours,
                    owner_id=state.owner_id,
                    reviewer_id=state.reviewer_id,
                )
            )

    return sorted(
        escalations,
        key=lambda item: (
            0 if item.severity == "critical" else 1,
            {"urgent": 0, "high": 1, "normal": 2, "low": 3}.get(item.priority, 9),
            -item.overdue_by_hours,
            -item.blocker_age_hours,
        ),
    )


def build_provider_benchmark(states: list[RunState]) -> list[ProviderBenchmarkRow]:
    grouped: dict[str, list[RunState]] = defaultdict(list)
    for state in states:
        provider_key = f"{state.provider_mode}|{state.provider_model}|{state.provider_profile}"
        grouped[provider_key].append(state)

    rows: list[ProviderBenchmarkRow] = []
    for provider_key, provider_states in grouped.items():
        completed_states = [state for state in provider_states if state.status == "completed"]
        trace_summaries = [summarize_trace(state.llm_trace) for state in provider_states]
        rows.append(
            ProviderBenchmarkRow(
                provider_key=provider_key,
                provider_mode=provider_states[0].provider_mode,
                provider_model=provider_states[0].provider_model,
                provider_profile=provider_states[0].provider_profile,
                run_count=len(provider_states),
                completed_runs=len(completed_states),
                completion_rate=_round_metric((len(completed_states) / len(provider_states)) * 100.0) if provider_states else 0.0,
                unstable_run_count=sum(1 for summary in trace_summaries if summary["health"] == "unstable"),
                fallback_heavy_runs=sum(1 for summary in trace_summaries if summary["fallback_rate"] >= 30.0),
                avg_completed_call_ms=_round_metric(
                    sum(summary["avg_duration_ms"] for summary in trace_summaries if summary["completed_calls"] > 0)
                    / max(1, len([summary for summary in trace_summaries if summary["completed_calls"] > 0]))
                ),
                avg_fallback_rate=_round_metric(sum(summary["fallback_rate"] for summary in trace_summaries) / len(trace_summaries))
                if trace_summaries
                else 0.0,
                avg_error_rate=_round_metric(sum(summary["error_rate"] for summary in trace_summaries) / len(trace_summaries))
                if trace_summaries
                else 0.0,
                avg_total_trace_ms=_round_metric(sum(summary["total_duration_ms"] for summary in trace_summaries) / len(trace_summaries))
                if trace_summaries
                else 0.0,
            )
        )
    return sorted(rows, key=lambda row: (-row.run_count, row.provider_key))
