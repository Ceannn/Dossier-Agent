from __future__ import annotations

from dossier_agent.models import MemoIntegrityGateReport, PolicyCheck, RunState
from dossier_agent.services.confidence import build_confidence_budget_report
from dossier_agent.services.evidence_firewall import build_evidence_firewall_report
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report
from dossier_agent.services.guardrails import build_policy_check_report
from dossier_agent.services.multi_agent_review import build_multi_agent_review_report
from dossier_agent.services.privacy_guard import build_privacy_guard_report


def build_memo_integrity_gate_report(state: RunState) -> MemoIntegrityGateReport:
    policy = build_policy_check_report(state)
    confidence = build_confidence_budget_report(state)
    multi_agent = build_multi_agent_review_report(state)
    firewall = build_evidence_firewall_report(state)
    financial = build_financial_fact_kernel_report(state)
    privacy = build_privacy_guard_report(state)
    checks: list[PolicyCheck] = list(policy.checks)
    checks.append(
        PolicyCheck(
            policy_id="confidence.publish_threshold",
            title="Confidence budget must allow publication",
            status="pass" if confidence.decision == "publish" else ("fail" if confidence.decision == "blocked" else "warn"),
            severity="critical" if confidence.decision == "blocked" else ("warning" if confidence.decision == "needs_review" else "info"),
            detail=f"Confidence decision is {confidence.decision} with score {confidence.confidence_score}.",
        )
    )
    checks.append(
        PolicyCheck(
            policy_id="multi_agent.audit_boundary",
            title="Multi-agent audit must not expose boundary violations",
            status="fail" if multi_agent.decision_impact == "blocked" else ("warn" if multi_agent.decision_impact == "needs_review" else "pass"),
            severity="critical" if multi_agent.decision_impact == "blocked" else ("warning" if multi_agent.decision_impact == "needs_review" else "info"),
            detail=f"Multi-agent review decision impact is {multi_agent.decision_impact}.",
        )
    )
    checks.append(
        PolicyCheck(
            policy_id="evidence_firewall.prompt_injection",
            title="Evidence Firewall must block prompt injection and source-control attacks",
            status="fail" if firewall.blocked else ("warn" if firewall.finding_count else "pass"),
            severity="critical" if firewall.blocked else ("warning" if firewall.finding_count else "info"),
            detail=f"Evidence Firewall found {firewall.finding_count} issue(s).",
            evidence_ids=firewall.sanitized_evidence_ids,
        )
    )
    checks.append(
        PolicyCheck(
            policy_id="financial_fact_kernel.consistency",
            title="Financial Fact Kernel must not find critical metric inconsistencies",
            status="fail" if financial.critical_issues else ("warn" if financial.issue_count else "pass"),
            severity="critical" if financial.critical_issues else ("warning" if financial.issue_count else "info"),
            detail=f"Financial Fact Kernel found {financial.issue_count} issue(s), {financial.critical_issues} critical.",
            evidence_ids=sorted({evidence_id for issue in financial.issues for evidence_id in issue.evidence_ids}),
        )
    )
    checks.append(
        PolicyCheck(
            policy_id="privacy_guard.no_critical_secrets",
            title="Privacy Guard must not find critical secrets before provider calls or replay persistence",
            status="fail" if privacy.critical_findings else ("warn" if privacy.finding_count else "pass"),
            severity="critical" if privacy.critical_findings else ("warning" if privacy.finding_count else "info"),
            detail=f"Privacy Guard found {privacy.finding_count} issue(s), {privacy.critical_findings} critical.",
        )
    )
    pass_count = len([check for check in checks if check.status == "pass"])
    warn_count = len([check for check in checks if check.status == "warn"])
    block_count = len([check for check in checks if check.status == "fail"])
    if block_count:
        decision = "block"
    elif warn_count:
        decision = "warn"
    else:
        decision = "pass"
    return MemoIntegrityGateReport(
        run_id=state.run_id,
        decision=decision,  # type: ignore[arg-type]
        gate_count=len(checks),
        pass_count=pass_count,
        warn_count=warn_count,
        block_count=block_count,
        checks=checks,
        confidence_budget=confidence,
        multi_agent_review=multi_agent,
        evidence_firewall=firewall,
        summary={
            "status": state.status,
            "final_memo_present": state.final_memo is not None,
            "approved_evidence_count": len(state.approved_evidence_ids),
            "policy_status": policy.overall_status,
            "financial_fact_issues": financial.issue_count,
            "financial_fact_critical_issues": financial.critical_issues,
            "privacy_findings": privacy.finding_count,
            "privacy_critical_findings": privacy.critical_findings,
        },
    )
