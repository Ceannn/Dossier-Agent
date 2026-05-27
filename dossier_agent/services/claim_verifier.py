from __future__ import annotations

from dossier_agent.models import ClaimVerificationReport, ClaimVerificationRow, RunState
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report
from dossier_agent.services.support import build_claim_support_matrix


def build_claim_verification_report(state: RunState) -> ClaimVerificationReport:
    evidence = state.final_memo.evidence_appendix if state.final_memo else state.evidence_items
    matrix = build_claim_support_matrix(state.run_id, state.memo_draft, evidence)
    financial = build_financial_fact_kernel_report(state)
    financial_issues_by_evidence: dict[str, list[str]] = {}
    for issue in financial.issues:
        for evidence_id in issue.evidence_ids:
            financial_issues_by_evidence.setdefault(evidence_id, []).append(issue.issue_id)

    rows: list[ClaimVerificationRow] = []
    for support_row in matrix.rows:
        issue_ids = sorted({issue_id for evidence_id in support_row.evidence_ids for issue_id in financial_issues_by_evidence.get(evidence_id, [])})
        if support_row.support_label == "unsupported":
            status = "unsupported"
            detail = (
                "No cited evidence could be mapped to this claim."
                if not support_row.evidence_ids
                else "Claim cites evidence, but the support score is below the publication threshold."
            )
        elif issue_ids or support_row.support_label in {"weak", "partial"}:
            status = "partial"
            detail = "Claim has evidence but needs reviewer attention for weak support or financial fact issues."
        else:
            status = "supported"
            detail = "Claim is supported by mapped approved evidence."
        rows.append(
            ClaimVerificationRow(
                claim=support_row.claim,
                citation_ids=support_row.citation_ids,
                evidence_ids=support_row.evidence_ids,
                support_label=support_row.support_label,
                support_score=support_row.support_score,
                status=status,  # type: ignore[arg-type]
                financial_issue_ids=issue_ids,
                detail=detail,
            )
        )

    supported = len([row for row in rows if row.status == "supported"])
    partial = len([row for row in rows if row.status == "partial"])
    unsupported = len([row for row in rows if row.status == "unsupported"])
    financial_issue_claims = len([row for row in rows if row.financial_issue_ids])
    return ClaimVerificationReport(
        run_id=state.run_id,
        total_claims=len(rows),
        supported_claims=supported,
        partial_claims=partial,
        unsupported_claims=unsupported,
        financial_issue_claims=financial_issue_claims,
        blocked=unsupported > 0,
        rows=rows,
        summary={
            "avg_support_score": matrix.avg_support_score,
            "strong_count": matrix.strong_count,
            "partial_count": matrix.partial_count,
            "weak_count": matrix.weak_count,
            "financial_fact_issue_count": financial.issue_count,
            "financial_critical_issues": financial.critical_issues,
        },
    )
