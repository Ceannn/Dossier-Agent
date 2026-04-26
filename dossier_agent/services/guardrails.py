from __future__ import annotations

from dossier_agent.models import PolicyCheck, PolicyCheckReport, RunState
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.memo import verify_citations
from dossier_agent.services.support import build_claim_support_matrix


def _status_counts(checks: list[PolicyCheck]) -> dict[str, int]:
    return {
        "pass": len([check for check in checks if check.status == "pass"]),
        "warn": len([check for check in checks if check.status == "warn"]),
        "fail": len([check for check in checks if check.status == "fail"]),
        "skipped": len([check for check in checks if check.status == "skipped"]),
    }


def build_policy_check_report(state: RunState) -> PolicyCheckReport:
    checks: list[PolicyCheck] = []
    unresolved = [conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]
    checks.append(
        PolicyCheck(
            policy_id="review.conflicts_resolved",
            title="All conflicts must be resolved before generation",
            status="fail" if unresolved else "pass",
            severity="critical" if unresolved else "info",
            detail=(
                f"{len(unresolved)} unresolved conflict(s) remain."
                if unresolved
                else "No unresolved conflicts remain."
            ),
            evidence_ids=[item_id for conflict in unresolved for item_id in (conflict.item_a_id, conflict.item_b_id)],
        )
    )

    if state.final_memo:
        approved_items = [item for item in state.evidence_items if item.id in state.approved_evidence_ids]
        citation_issues = verify_citations(state.final_memo.markdown, approved_items, state.evidence_items)
        checks.append(
            PolicyCheck(
                policy_id="citation.integrity_p0",
                title="Final memo citations must be valid and approved",
                status="fail" if citation_issues else "pass",
                severity="critical" if citation_issues else "info",
                detail=(
                    f"{len(citation_issues)} citation integrity issue(s) found."
                    if citation_issues
                    else "No citation integrity issues found."
                ),
            )
        )
        matrix = build_claim_support_matrix(state.run_id, state.final_memo.markdown, state.final_memo.evidence_appendix)
        weak_rows = [row for row in matrix.rows if row.support_label in {"weak", "unsupported"}]
        checks.append(
            PolicyCheck(
                policy_id="support.weak_claims_warn",
                title="Memo claims should have sufficient support",
                status="warn" if weak_rows else "pass",
                severity="warning" if weak_rows else "info",
                detail=(
                    f"{len(weak_rows)} claim(s) have weak or unsupported evidence backing."
                    if weak_rows
                    else "All cited claims have at least partial support."
                ),
                evidence_ids=sorted({evidence_id for row in weak_rows for evidence_id in row.evidence_ids}),
            )
        )
    else:
        checks.append(
            PolicyCheck(
                policy_id="citation.integrity_p0",
                title="Final memo citations must be valid and approved",
                status="skipped",
                severity="info",
                detail="Skipped because the run has no final memo yet.",
            )
        )
        checks.append(
            PolicyCheck(
                policy_id="support.weak_claims_warn",
                title="Memo claims should have sufficient support",
                status="skipped",
                severity="info",
                detail="Skipped because the run has no final memo yet.",
            )
        )

    gaps = build_evidence_gap_report(state)
    checks.append(
        PolicyCheck(
            policy_id="evidence.gaps_warn",
            title="Decision memo should surface material evidence gaps",
            status="fail" if gaps.critical_gaps else ("warn" if gaps.warning_gaps else "pass"),
            severity="critical" if gaps.critical_gaps else ("warning" if gaps.warning_gaps else "info"),
            detail=f"{gaps.critical_gaps} critical and {gaps.warning_gaps} warning evidence gap(s) found.",
            evidence_ids=sorted({evidence_id for gap in gaps.gaps for evidence_id in gap.related_evidence_ids}),
        )
    )

    if state.status == "completed":
        checks.append(
            PolicyCheck(
                policy_id="workflow.completed_artifact",
                title="Completed runs must have an artifact",
                status="pass" if state.final_memo else "fail",
                severity="critical" if not state.final_memo else "info",
                detail="Final memo artifact is present." if state.final_memo else "Run is completed but final memo is missing.",
            )
        )

    counts = _status_counts(checks)
    overall = "fail" if counts["fail"] else ("warn" if counts["warn"] else ("skipped" if counts["skipped"] == len(checks) else "pass"))
    return PolicyCheckReport(
        run_id=state.run_id,
        overall_status=overall,  # type: ignore[arg-type]
        pass_count=counts["pass"],
        warn_count=counts["warn"],
        fail_count=counts["fail"],
        skipped_count=counts["skipped"],
        checks=checks,
    )
