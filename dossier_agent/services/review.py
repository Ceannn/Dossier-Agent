from __future__ import annotations

from dossier_agent.models import (
    ConflictCard,
    ConflictPair,
    EvidenceLineageCard,
    ReviewAction,
    ReviewDecision,
    ReviewEvidenceGroup,
    ReviewPayload,
    SourceSummaryCard,
    RunState,
    utcnow,
)
from dossier_agent.services.analysis import assess_source_reliability
from dossier_agent.services.conflicts import conflict_feature_summary, recommend_conflict_resolution


VALID_CONFLICT_RESOLUTIONS = {"keep_a", "keep_b", "keep_both", "delete_both"}


def validate_review_actions(actions: list[ReviewAction]) -> None:
    for action in actions:
        if action.action_type != "resolve_conflict":
            continue
        resolution = action.detail.get("resolution")
        if resolution not in VALID_CONFLICT_RESOLUTIONS:
            raise ValueError(
                "resolve_conflict actions require detail.resolution in "
                "{keep_a, keep_b, keep_both, delete_both}."
            )
        rationale = action.detail.get("user_rationale", "")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("resolve_conflict actions require a non-empty detail.user_rationale.")


def apply_review_actions(state: RunState, actions: list[ReviewAction], approved: bool) -> ReviewDecision:
    validate_review_actions(actions)
    item_map = {item.id: item for item in state.evidence_items}
    conflict_map = {conflict.id: conflict for conflict in state.conflicts}

    for action in actions:
        if action.action_type == "delete_evidence" and action.target_id in item_map:
            item_map[action.target_id].status = "deleted_by_user"
        if action.action_type == "resolve_conflict" and action.target_id in conflict_map:
            resolution = action.detail.get("resolution", "unresolved")
            conflict_map[action.target_id].resolution = resolution
            conflict_map[action.target_id].resolved_by = "user"
            conflict_map[action.target_id].resolution_rationale = action.detail["user_rationale"].strip()

    approved_ids = compute_approved_evidence_ids(state)
    decision = ReviewDecision(
        run_id=state.run_id,
        actions=actions,
        approved=approved,
        approved_at=utcnow() if approved else None,
        approved_evidence_ids=approved_ids,
    )
    state.review_decision = decision
    state.approved_evidence_ids = approved_ids
    return decision


def unresolved_conflicts(conflicts: list[ConflictPair]) -> list[ConflictPair]:
    return [conflict for conflict in conflicts if conflict.resolution == "unresolved"]


def compute_approved_evidence_ids(state: RunState) -> list[str]:
    excluded: set[str] = {item.id for item in state.evidence_items if item.status != "active"}
    for conflict in state.conflicts:
        if conflict.resolution == "keep_a":
            excluded.add(conflict.item_b_id)
        elif conflict.resolution == "keep_b":
            excluded.add(conflict.item_a_id)
        elif conflict.resolution == "delete_both":
            excluded.add(conflict.item_a_id)
            excluded.add(conflict.item_b_id)
    return [item.id for item in state.evidence_items if item.id not in excluded and item.status == "active"]


def build_review_payload(state: RunState) -> ReviewPayload:
    subquestions = {subquestion.id: subquestion for subquestion in state.research_plan}
    item_map = {item.id: item for item in state.evidence_items}
    evidence_groups: list[ReviewEvidenceGroup] = []
    extraction_map = {extraction.id: extraction for extraction in state.raw_extractions}
    evidence_lineage: list[EvidenceLineageCard] = []
    source_cards: dict[str, SourceSummaryCard] = {}

    for subquestion in state.research_plan:
        grouped_items = [
            item
            for item in state.evidence_items
            if item.sub_question_id == subquestion.id and item.status == "active"
        ]
        evidence_groups.append(
            ReviewEvidenceGroup(
                sub_question_id=subquestion.id,
                sub_question=subquestion.question,
                rationale=subquestion.rationale,
                items=grouped_items,
            )
        )

    for extraction in state.raw_extractions:
        assessment = assess_source_reliability(extraction.source)
        if extraction.source.uri not in source_cards:
            source_cards[extraction.source.uri] = SourceSummaryCard(
                source_uri=extraction.source.uri,
                source_title=extraction.source.title,
                source_type=extraction.source.type,
                source_kind=assessment.source_kind,
                reliability_label=assessment.reliability_label,
                extraction_count=0,
                evidence_count=0,
                conflict_count=0,
                location_count=0,
                reason=assessment.reason,
            )
        card = source_cards[extraction.source.uri]
        card.extraction_count += 1
        if extraction.source.location:
            card.location_count += 1

    orphan_items = [
        item
        for item in state.evidence_items
        if item.status == "active" and item.sub_question_id not in subquestions
    ]
    if orphan_items:
        evidence_groups.append(
            ReviewEvidenceGroup(
                sub_question_id="unassigned",
                sub_question="Unassigned evidence",
                rationale="Evidence items that are not mapped to a known sub-question.",
                items=orphan_items,
            )
        )

    for item in state.evidence_items:
        extraction = extraction_map.get(item.raw_extraction_id)
        source_title = item.source.title
        subquestion = subquestions.get(item.sub_question_id)
        evidence_lineage.append(
            EvidenceLineageCard(
                evidence_id=item.id,
                claim=item.claim,
                verbatim=item.verbatim,
                source_uri=item.source.uri,
                source_title=source_title,
                source_type=item.source.type,
                location=item.source.location,
                sub_question_id=item.sub_question_id,
                sub_question=subquestion.question if subquestion else None,
                raw_extraction_id=item.raw_extraction_id,
                source_chunk_id=item.source_chunk_id,
                raw_extraction_preview=(extraction.content[:180] if extraction else item.verbatim[:180]),
                conflicts_with=item.conflicts_with,
                status=item.status,
            )
        )
        if item.source.uri in source_cards and item.status == "active":
            source_cards[item.source.uri].evidence_count += 1

    source_conflict_ids: dict[str, set[str]] = {uri: set() for uri in source_cards}
    for conflict in state.conflicts:
        for item_id in (conflict.item_a_id, conflict.item_b_id):
            item = item_map.get(item_id)
            if item and item.source.uri in source_conflict_ids:
                source_conflict_ids[item.source.uri].add(conflict.id)
    for uri, conflict_ids in source_conflict_ids.items():
        source_cards[uri].conflict_count = len(conflict_ids)

    return ReviewPayload(
        run_id=state.run_id,
        question=state.question,
        owner_id=state.owner_id,
        reviewer_id=state.reviewer_id,
        review_stage=state.review_stage,
        priority=state.priority,
        due_at=state.due_at,
        owner_submission_note=state.owner_submission_note,
        reviewer_decision_note=state.reviewer_decision_note,
        research_plan=state.research_plan,
        source_cards=sorted(source_cards.values(), key=lambda card: (-card.conflict_count, card.source_uri)),
        evidence_lineage=sorted(evidence_lineage, key=lambda card: card.evidence_id),
        evidence_groups=evidence_groups,
        memory_suggestions=state.memory_suggestions,
        conflicts=state.conflicts,
        conflict_cards=[
            ConflictCard(
                conflict_id=conflict.id,
                reason=conflict.reason,
                resolution=conflict.resolution,
                item_a=item_map[conflict.item_a_id],
                item_b=item_map[conflict.item_b_id],
                resolution_rationale=conflict.resolution_rationale,
                **conflict_feature_summary(item_map[conflict.item_a_id], item_map[conflict.item_b_id]),
                review_recommendation=recommend_conflict_resolution(
                    item_map[conflict.item_a_id],
                    item_map[conflict.item_b_id],
                ),
            )
            for conflict in state.conflicts
            if conflict.item_a_id in item_map and conflict.item_b_id in item_map
        ],
        outline=state.outline,
        allowed_conflict_resolutions=sorted(VALID_CONFLICT_RESOLUTIONS),
    )
