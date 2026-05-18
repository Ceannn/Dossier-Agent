from __future__ import annotations

import re

from dossier_agent.models import (
    EvidenceItem,
    MultiAgentFinding,
    MultiAgentReviewReport,
    MultiAgentRole,
    MultiAgentRoleReview,
    RunState,
)
from dossier_agent.services.confidence import build_confidence_budget_report
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.guardrails import build_policy_check_report
from dossier_agent.services.memo import verify_citations
from dossier_agent.services.support import build_claim_support_matrix


POSITIVE_TERMS = (
    "increase",
    "increased",
    "growth",
    "grew",
    "improved",
    "record",
    "strong",
    "retention",
    "profit",
    "margin",
    "launch",
    "demand",
    "beat",
)
NEGATIVE_TERMS = (
    "risk",
    "decline",
    "decreased",
    "loss",
    "pressure",
    "competition",
    "concentration",
    "warning",
    "uncertain",
    "may",
    "could",
    "lawsuit",
    "investigation",
    "impairment",
)


def _approved_items(state: RunState) -> list[EvidenceItem]:
    approved_ids = set(state.approved_evidence_ids)
    if approved_ids:
        return [item for item in state.evidence_items if item.status == "active" and item.id in approved_ids]
    return [item for item in state.evidence_items if item.status == "active"]


def _score_item(item: EvidenceItem, terms: tuple[str, ...]) -> int:
    text = f"{item.claim} {item.verbatim}".lower()
    return sum(1 for term in terms if term in text)


def _finding(
    *,
    role: MultiAgentRole,
    title: str,
    detail: str,
    evidence_ids: list[str] | None = None,
    severity: str = "info",
    recommendation: str = "",
    related_conflict_ids: list[str] | None = None,
) -> MultiAgentFinding:
    return MultiAgentFinding(
        role=role,
        severity=severity,  # type: ignore[arg-type]
        title=title,
        detail=detail,
        evidence_ids=evidence_ids or [],
        related_conflict_ids=related_conflict_ids or [],
        recommendation=recommendation,
    )


def _bull_case_review(items: list[EvidenceItem]) -> MultiAgentRoleReview:
    ranked = sorted(items, key=lambda item: (_score_item(item, POSITIVE_TERMS), len(item.claim)), reverse=True)
    findings: list[MultiAgentFinding] = []
    for item in ranked[:3]:
        if _score_item(item, POSITIVE_TERMS) <= 0 and findings:
            continue
        findings.append(
            _finding(
                role="bull_case",
                title="Strongest supported upside signal",
                detail=item.claim,
                evidence_ids=[item.id],
                recommendation="Use this only as a supported positive point, not as proof of the final recommendation.",
            )
        )
    if not findings:
        findings.append(
            _finding(
                role="bull_case",
                title="No clear upside thesis found",
                detail="Approved evidence does not contain a strong positive operating or financial signal.",
                severity="warning",
                recommendation="Ask for more primary evidence before presenting a bull case.",
            )
        )
    cited = sorted({evidence_id for finding in findings for evidence_id in finding.evidence_ids})
    return MultiAgentRoleReview(
        role="bull_case",
        stance="Find the strongest defensible upside thesis from approved evidence only.",
        findings=findings,
        cited_evidence_ids=cited,
        summary=f"Bull case produced {len(findings)} bounded finding(s).",
    )


def _bear_case_review(state: RunState, items: list[EvidenceItem]) -> MultiAgentRoleReview:
    findings: list[MultiAgentFinding] = []
    unresolved = [conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]
    if unresolved:
        findings.append(
            _finding(
                role="bear_case",
                title="Unresolved evidence conflict",
                detail=f"{len(unresolved)} conflict(s) remain unresolved before generation can be trusted.",
                severity="critical",
                recommendation="Resolve conflicts before using the memo as a decision artifact.",
                related_conflict_ids=[conflict.id for conflict in unresolved[:5]],
            )
        )

    ranked = sorted(items, key=lambda item: (_score_item(item, NEGATIVE_TERMS), len(item.claim)), reverse=True)
    for item in ranked[:3]:
        if _score_item(item, NEGATIVE_TERMS) <= 0 and findings:
            continue
        findings.append(
            _finding(
                role="bear_case",
                title="Material downside or uncertainty signal",
                detail=item.claim,
                evidence_ids=[item.id],
                severity="warning",
                recommendation="Keep this visible as a counterpoint in the final dossier.",
            )
        )

    gaps = build_evidence_gap_report(state)
    for gap in gaps.gaps[:3]:
        findings.append(
            _finding(
                role="bear_case",
                title=gap.title,
                detail=gap.detail,
                evidence_ids=gap.related_evidence_ids,
                severity=gap.severity,
                recommendation=gap.recommended_action,
            )
        )

    if not findings:
        findings.append(
            _finding(
                role="bear_case",
                title="No obvious bearish challenge found",
                detail="Approved evidence has no detected unresolved conflict, critical gap, or obvious risk-language signal.",
                recommendation="Still require human review for high-stakes use.",
            )
        )
    cited = sorted({evidence_id for finding in findings for evidence_id in finding.evidence_ids})
    return MultiAgentRoleReview(
        role="bear_case",
        stance="Attack the thesis using conflicts, gaps, and approved evidence only.",
        findings=findings,
        cited_evidence_ids=cited,
        summary=f"Bear case produced {len(findings)} challenge finding(s).",
    )


def _audit_review(state: RunState, items: list[EvidenceItem]) -> MultiAgentRoleReview:
    findings: list[MultiAgentFinding] = []
    violations: list[str] = []
    approved_ids = {item.id for item in items}
    all_ids = {item.id for item in state.evidence_items}
    unresolved = [conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]
    if unresolved:
        violations.append(f"{len(unresolved)} unresolved conflict(s)")
        findings.append(
            _finding(
                role="audit",
                title="Conflict gate blocks publication",
                detail="The run still contains unresolved conflicts.",
                severity="critical",
                recommendation="Resolve or delete conflicting evidence before publication.",
                related_conflict_ids=[conflict.id for conflict in unresolved[:5]],
            )
        )

    memo_text = state.final_memo.markdown if state.final_memo else state.memo_draft
    citation_issues = verify_citations(memo_text, items, state.evidence_items) if memo_text else state.citation_issues
    for issue in citation_issues[:5]:
        severity = "critical" if issue.issue_type in {"phantom_citation", "unapproved_citation"} else "warning"
        findings.append(
            _finding(
                role="audit",
                title=f"Citation issue: {issue.issue_type}",
                detail=f"{issue.location}: {issue.detail}",
                severity=severity,
                recommendation="Repair citations before treating the memo as approved.",
            )
        )
    if citation_issues:
        violations.append(f"{len(citation_issues)} citation issue(s)")

    for citation_id in re.findall(r"\[E(\d+)\]", memo_text or ""):
        evidence_id = f"E{citation_id}"
        if evidence_id in all_ids and evidence_id not in approved_ids:
            violations.append(f"{evidence_id} is cited but not approved")

    policy = build_policy_check_report(state)
    for check in policy.checks:
        if check.status == "fail":
            findings.append(
                _finding(
                    role="audit",
                    title=check.title,
                    detail=check.detail,
                    evidence_ids=check.evidence_ids,
                    severity=check.severity,
                    recommendation="Clear the policy gate before publication.",
                )
            )
    if policy.fail_count:
        violations.append(f"{policy.fail_count} failing policy check(s)")

    support = (
        build_claim_support_matrix(state.run_id, memo_text, items)
        if memo_text
        else None
    )
    if support and (support.weak_count or support.unsupported_count):
        findings.append(
            _finding(
                role="audit",
                title="Weak claim support",
                detail=(
                    f"Support matrix has {support.weak_count} weak and "
                    f"{support.unsupported_count} unsupported claim(s)."
                ),
                severity="warning",
                recommendation="Revise or remove weakly supported claims.",
            )
        )

    if not findings:
        findings.append(
            _finding(
                role="audit",
                title="No audit blocker detected",
                detail="Citations, conflicts, policy checks, and support matrix do not expose a blocking issue.",
                recommendation="Proceed to human final review.",
            )
        )
    return MultiAgentRoleReview(
        role="audit",
        stance="Validate boundaries: approved evidence only, no unresolved conflicts, no citation or policy violations.",
        safe_to_use=not violations,
        findings=findings,
        cited_evidence_ids=sorted({evidence_id for finding in findings for evidence_id in finding.evidence_ids}),
        violations=sorted(set(violations)),
        summary=f"Audit found {len(violations)} boundary violation type(s).",
    )


def _validate_role_boundaries(reviews: list[MultiAgentRoleReview], approved_ids: set[str]) -> list[MultiAgentRoleReview]:
    validated: list[MultiAgentRoleReview] = []
    for review in reviews:
        violations = list(review.violations)
        for finding in review.findings:
            disallowed = sorted(set(finding.evidence_ids) - approved_ids)
            if disallowed:
                violations.append(f"{review.role} cited unapproved evidence: {', '.join(disallowed)}")
        review.violations = sorted(set(violations))
        review.safe_to_use = review.safe_to_use and not review.violations
        validated.append(review)
    return validated


def build_multi_agent_review_report(state: RunState) -> MultiAgentReviewReport:
    items = _approved_items(state)
    approved_ids = {item.id for item in items}
    budget = build_confidence_budget_report(state)
    reviews = _validate_role_boundaries(
        [
            _bull_case_review(items),
            _bear_case_review(state, items),
            _audit_review(state, items),
        ],
        approved_ids,
    )
    critical_findings = [
        finding
        for review in reviews
        for finding in review.findings
        if finding.severity == "critical"
    ]
    warning_findings = [
        finding
        for review in reviews
        for finding in review.findings
        if finding.severity == "warning"
    ]
    boundary_violations = [violation for review in reviews for violation in review.violations]
    if budget.decision == "blocked" or critical_findings or boundary_violations:
        decision = "blocked"
    elif budget.decision == "publish" and not warning_findings:
        decision = "publish"
    else:
        decision = "needs_review"

    confidence_delta = 0.0
    confidence_delta -= len(critical_findings) * 8.0
    confidence_delta -= len(warning_findings) * 2.0
    confidence_delta -= len(boundary_violations) * 5.0
    if decision == "publish":
        confidence_delta += 2.0
    confidence_delta = round(max(-35.0, min(5.0, confidence_delta)), 2)

    recommended_actions: list[str] = []
    for review in reviews:
        for finding in review.findings:
            if finding.recommendation and finding.recommendation not in recommended_actions:
                recommended_actions.append(finding.recommendation)
    if budget.blocking_risks:
        recommended_actions.extend(risk for risk in budget.blocking_risks if risk not in recommended_actions)

    return MultiAgentReviewReport(
        run_id=state.run_id,
        agents=reviews,
        decision_impact=decision,  # type: ignore[arg-type]
        confidence_delta=confidence_delta,
        recommended_actions=recommended_actions[:8],
        summary=(
            "Multi-agent review is a bounded pressure-test layer: bull and bear agents argue from "
            "approved evidence, while audit enforces citations, conflict gates, policy checks, and support quality."
        ),
        confidence_budget=budget,
    )
