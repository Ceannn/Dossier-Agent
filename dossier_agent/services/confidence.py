from __future__ import annotations

from dossier_agent.models import ConfidenceBudgetComponent, ConfidenceBudgetReport, RunState
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.guardrails import build_policy_check_report
from dossier_agent.services.memo import verify_citations
from dossier_agent.services.support import build_claim_support_matrix


def _component(component_id: str, label: str, score: float, weight: float, detail: str) -> ConfidenceBudgetComponent:
    bounded = round(max(0.0, min(score, 100.0)), 2)
    if bounded >= 80:
        status = "pass"
    elif bounded >= 55:
        status = "warn"
    else:
        status = "fail"
    return ConfidenceBudgetComponent(
        component_id=component_id,
        label=label,
        score=bounded,
        weight=weight,
        status=status,  # type: ignore[arg-type]
        detail=detail,
    )


def build_confidence_budget_report(state: RunState) -> ConfidenceBudgetReport:
    trace = summarize_trace(state.llm_trace)
    gaps = build_evidence_gap_report(state)
    policy = build_policy_check_report(state)
    approved_items = [item for item in state.evidence_items if item.id in state.approved_evidence_ids]
    citation_issues = verify_citations(state.memo_draft, approved_items, state.evidence_items) if state.memo_draft else state.citation_issues
    support = (
        build_claim_support_matrix(state.run_id, state.memo_draft, state.final_memo.evidence_appendix)
        if state.final_memo and state.memo_draft
        else None
    )
    active_items = [item for item in state.evidence_items if item.status == "active"]
    source_count = len({item.source.uri for item in active_items})
    unresolved_conflicts = [conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]

    source_score = 100.0
    if len(active_items) < 4:
        source_score -= 25
    if source_count < 2:
        source_score -= 25
    if gaps.critical_gaps:
        source_score -= 35
    if gaps.warning_gaps:
        source_score -= min(20, gaps.warning_gaps * 8)

    citation_score = 100.0 - min(100.0, len(citation_issues) * 35.0)
    conflict_score = 100.0 - min(100.0, len(unresolved_conflicts) * 50.0)
    if state.conflicts and not unresolved_conflicts:
        conflict_score = max(82.0, conflict_score - 8.0)

    support_score = 50.0
    if support is not None:
        support_score = support.avg_support_score * 100.0
        support_score -= support.unsupported_count * 12.0
        support_score -= support.weak_count * 5.0

    execution_score = 100.0
    execution_score -= min(40.0, trace["fallback_rate"] * 0.6)
    execution_score -= min(40.0, trace["error_rate"])
    if state.status != "completed":
        execution_score -= 35.0

    policy_score = 100.0
    policy_score -= policy.fail_count * 35.0
    policy_score -= policy.warn_count * 12.0

    components = [
        _component("source_coverage", "Source Coverage", source_score, 0.22, f"{len(active_items)} evidence item(s), {source_count} source URI(s), gaps={gaps.critical_gaps}/{gaps.warning_gaps}"),
        _component("citation_integrity", "Citation Integrity", citation_score, 0.24, f"{len(citation_issues)} citation issue(s)"),
        _component("conflict_resolution", "Conflict Resolution", conflict_score, 0.18, f"{len(unresolved_conflicts)} unresolved conflict(s) out of {len(state.conflicts)}"),
        _component("claim_support", "Claim Support", support_score, 0.18, f"avg_support={support.avg_support_score if support else 0.0}, weak={support.weak_count if support else 0}, unsupported={support.unsupported_count if support else 0}"),
        _component("execution_health", "Execution Health", execution_score, 0.10, f"trace_health={trace['health']}, fallback_rate={trace['fallback_rate']}%, error_rate={trace['error_rate']}%"),
        _component("policy_gate", "Policy Gate", policy_score, 0.08, f"policy fails={policy.fail_count}, warnings={policy.warn_count}"),
    ]
    score = round(sum(component.score * component.weight for component in components), 2)
    blocking_risks: list[str] = []
    if citation_issues:
        blocking_risks.append("Citation integrity issues remain.")
    if unresolved_conflicts:
        blocking_risks.append("Unresolved conflicts remain.")
    if gaps.critical_gaps:
        blocking_risks.append("Critical evidence gaps remain.")
    if policy.fail_count:
        blocking_risks.append("Policy gate has failing checks.")
    if state.status != "completed":
        blocking_risks.append(f"Run is not completed: {state.status}.")

    if blocking_risks:
        decision = "blocked"
    elif score >= 80:
        decision = "publish"
    else:
        decision = "needs_review"
    return ConfidenceBudgetReport(
        run_id=state.run_id,
        confidence_score=score,
        safe_to_publish=decision == "publish",
        decision=decision,  # type: ignore[arg-type]
        blocking_risks=blocking_risks,
        components=components,
        summary={
            "evidence_items": len(active_items),
            "source_count": source_count,
            "citation_issues": len(citation_issues),
            "unresolved_conflicts": len(unresolved_conflicts),
            "critical_gaps": gaps.critical_gaps,
            "warning_gaps": gaps.warning_gaps,
            "trace_health": trace["health"],
        },
    )
