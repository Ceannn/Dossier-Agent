from __future__ import annotations

from dossier_agent.models import GraphTraceNode, RunEvent, RunState
from dossier_agent.services.retrieval import retrieval_summary


def _duration_for(state: RunState, stage: str, operation: str | None = None) -> float | None:
    durations = [
        event.duration_ms
        for event in state.llm_trace
        if event.stage == stage and (operation is None or event.operation == operation) and event.duration_ms is not None
    ]
    if not durations:
        return None
    return round(sum(durations), 2)


def _fallback_for(state: RunState, stage: str) -> bool:
    return any(event.stage == stage and event.fallback_used for event in state.llm_trace)


def _status(current_step: str, completed: bool, node: str) -> str:
    if completed:
        return "completed"
    if current_step == node:
        return "running"
    return "pending"


def build_graph_trace(state: RunState, events: list[RunEvent]) -> list[GraphTraceNode]:
    completed = state.status == "completed"
    event_types = {event.event_type for event in events}
    approved = "reviewer_approved" in event_types or completed
    nodes = [
        GraphTraceNode(
            node_id="intake",
            label="Intake",
            status="completed" if state.sources else "pending",
            input_summary=f"{len(state.sources)} source(s)",
            output_summary="Sources validated and normalized." if state.sources else "",
        ),
        GraphTraceNode(
            node_id="planning",
            label="Planner",
            status="completed" if state.research_plan else _status(state.current_step, completed, "planning"),
            duration_ms=_duration_for(state, "planning", "plan"),
            fallback_used=_fallback_for(state, "planning"),
            input_summary=state.question[:180],
            output_summary=f"{len(state.research_plan)} sub-question(s)",
        ),
        GraphTraceNode(
            node_id="retrieval",
            label="Hybrid Retrieval",
            status="completed" if state.retrieval_report else _status(state.current_step, completed, "retrieval"),
            duration_ms=_duration_for(state, "retrieval", "hybrid_retrieval"),
            fallback_used=bool(state.retrieval_report and state.retrieval_report.fallback_used) or _fallback_for(state, "retrieval"),
            input_summary=f"{len(state.research_plan)} sub-question(s)",
            output_summary=retrieval_summary(state.retrieval_report),
        ),
        GraphTraceNode(
            node_id="evidence",
            label="Evidence Assembly",
            status="completed" if state.evidence_items else _status(state.current_step, completed, "evidence_assembly"),
            duration_ms=_duration_for(state, "evidence_assembly"),
            fallback_used=_fallback_for(state, "evidence_assembly"),
            input_summary=f"{len(state.raw_extractions)} extraction(s)",
            output_summary=f"{len(state.evidence_items)} evidence item(s)",
        ),
        GraphTraceNode(
            node_id="conflict",
            label="Conflict Detection",
            status="completed" if state.evidence_items else _status(state.current_step, completed, "evidence_assembly"),
            duration_ms=_duration_for(state, "evidence_assembly", "judge_conflict"),
            fallback_used=_fallback_for(state, "evidence_assembly"),
            input_summary=f"{len(state.evidence_items)} evidence item(s)",
            output_summary=f"{len(state.conflicts)} conflict(s)",
        ),
        GraphTraceNode(
            node_id="review",
            label="Human Review",
            status="completed" if approved else ("running" if state.status == "awaiting_review" else "pending"),
            input_summary=f"{len(state.conflicts)} conflict(s)",
            output_summary=state.review_stage,
        ),
        GraphTraceNode(
            node_id="generation",
            label="Constrained Generation",
            status="completed" if state.memo_draft else _status(state.current_step, completed, "generation"),
            duration_ms=_duration_for(state, "generation", "generate_section"),
            fallback_used=_fallback_for(state, "generation"),
            input_summary=f"{len(state.approved_evidence_ids)} approved evidence item(s)",
            output_summary=f"{len(state.section_drafts)} section draft(s)",
        ),
        GraphTraceNode(
            node_id="export",
            label="Citation Gate + Export",
            status="completed" if state.final_memo else _status(state.current_step, completed, "export"),
            duration_ms=_duration_for(state, "export", "repair_memo"),
            fallback_used=_fallback_for(state, "export"),
            input_summary=f"{len(state.citation_issues)} citation issue(s)",
            output_summary="Artifact ready." if state.final_memo else state.error or "",
        ),
    ]
    return nodes
