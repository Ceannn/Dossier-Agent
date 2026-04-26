from __future__ import annotations

from dossier_agent.models import EvidenceGap, EvidenceGapReport, RunState
from dossier_agent.services.analysis import assess_source_reliability


def _severity_for(count: int, primary_count: int) -> str:
    if count == 0:
        return "critical"
    if count < 2 or primary_count == 0:
        return "warning"
    return "info"


def build_evidence_gap_report(state: RunState) -> EvidenceGapReport:
    gaps: list[EvidenceGap] = []
    active_items = [item for item in state.evidence_items if item.status == "active"]
    item_map = {item.id: item for item in active_items}

    for subquestion in state.research_plan:
        items = [item for item in active_items if item.sub_question_id == subquestion.id]
        if not items:
            gaps.append(
                EvidenceGap(
                    target_type="subquestion",
                    target_id=subquestion.id,
                    severity="critical",
                    title=f"No evidence for {subquestion.id}",
                    detail=f"No active evidence items address: {subquestion.question}",
                    recommended_action="Add or retrieve source material that directly addresses this subquestion.",
                )
            )

    if state.outline:
        for section in state.outline.sections:
            related = [item_map[item_id] for item_id in section.relevant_evidence_ids if item_id in item_map]
            primary_count = len([
                item
                for item in related
                if assess_source_reliability(item.source).reliability_label == "primary"
            ])
            severity = _severity_for(len(related), primary_count)
            if severity == "info":
                continue
            title = "No mapped evidence" if not related else "Thin or non-primary support"
            detail = (
                f"Section '{section.title}' has {len(related)} active mapped evidence item(s) "
                f"and {primary_count} primary-source item(s)."
            )
            gaps.append(
                EvidenceGap(
                    target_type="section",
                    target_id=section.id,
                    severity=severity,  # type: ignore[arg-type]
                    title=title,
                    detail=detail,
                    recommended_action="Strengthen this section with at least two active items and one primary source.",
                    related_evidence_ids=[item.id for item in related],
                )
            )

    unresolved = [conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]
    for conflict in unresolved:
        gaps.append(
            EvidenceGap(
                target_type="memo",
                target_id=conflict.id,
                severity="critical",
                title="Unresolved conflict blocks trusted generation",
                detail=f"Conflict {conflict.id} remains unresolved: {conflict.reason}",
                recommended_action="Owner must submit a resolution and rationale before reviewer approval.",
                related_evidence_ids=[conflict.item_a_id, conflict.item_b_id],
            )
        )

    source_uris = {item.source.uri for item in active_items}
    if len(source_uris) < 2 and active_items:
        gaps.append(
            EvidenceGap(
                target_type="source",
                target_id="source_diversity",
                severity="warning",
                title="Single-source evidence base",
                detail="All active evidence comes from one source URI.",
                recommended_action="Add a second independent source before treating the recommendation as high confidence.",
                related_evidence_ids=[item.id for item in active_items],
            )
        )

    return EvidenceGapReport(
        run_id=state.run_id,
        total_gaps=len(gaps),
        critical_gaps=len([gap for gap in gaps if gap.severity == "critical"]),
        warning_gaps=len([gap for gap in gaps if gap.severity == "warning"]),
        gaps=gaps,
    )
