from __future__ import annotations

import hashlib
import json
from typing import Any

from dossier_agent.models import FlightRecorderReport, FlightRecorderStep, LLMTraceEvent, RunState
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.graph_trace import build_graph_trace
from dossier_agent.services.memo import extract_citation_ids


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _stage_events(events: list[LLMTraceEvent], stage: str) -> list[LLMTraceEvent]:
    return [event for event in events if event.stage == stage and event.status != "started"]


def _provider_call_ids(events: list[LLMTraceEvent]) -> list[str]:
    return [
        str(event.metadata["provider_call_id"])
        for event in events
        if event.metadata.get("provider_call_id")
    ]


def _token_usage(events: list[LLMTraceEvent]) -> dict[str, int]:
    prompt = 0
    completion = 0
    total = 0
    for event in events:
        usage = event.metadata.get("token_usage") or {}
        prompt += int(usage.get("prompt_tokens") or 0)
        completion += int(usage.get("completion_tokens") or 0)
        total += int(usage.get("total_tokens") or 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _estimated_cost(events: list[LLMTraceEvent]) -> float | None:
    costs = [
        float(event.metadata["estimated_cost_usd"])
        for event in events
        if event.metadata.get("estimated_cost_usd") is not None
    ]
    return round(sum(costs), 8) if costs else None


def _step(
    *,
    step_id: str,
    label: str,
    status: str,
    stage_events: list[LLMTraceEvent],
    input_payload: Any,
    output_payload: Any,
    input_summary: str,
    output_summary: str,
    cited_evidence_ids: list[str] | None = None,
    policy_outcomes: list[str] | None = None,
    error_snapshot: str | None = None,
) -> FlightRecorderStep:
    durations = [event.duration_ms for event in stage_events if event.duration_ms is not None]
    return FlightRecorderStep(
        step_id=step_id,
        label=label,
        status=status,
        input_hash=_hash_payload(input_payload),
        output_hash=_hash_payload(output_payload),
        input_summary=input_summary,
        output_summary=output_summary,
        duration_ms=round(sum(durations), 2) if durations else None,
        fallback_used=any(event.fallback_used or event.status == "fallback" for event in stage_events),
        provider_call_ids=_provider_call_ids(stage_events),
        token_usage=_token_usage(stage_events),
        estimated_cost_usd=_estimated_cost(stage_events),
        cited_evidence_ids=cited_evidence_ids or [],
        policy_outcomes=policy_outcomes or [],
        error_snapshot=error_snapshot,
    )


def build_flight_recorder_report(state: RunState) -> FlightRecorderReport:
    trace_summary = summarize_trace(state.llm_trace)
    graph_nodes = build_graph_trace(state, [])
    graph_status = {node.node_id: node.status for node in graph_nodes}
    cited_ids = sorted(set(extract_citation_ids(state.memo_draft or (state.final_memo.markdown if state.final_memo else ""))))
    source_payload = [source.model_dump(mode="json") for source in state.sources]

    steps = [
        _step(
            step_id="intake",
            label="Intake",
            status=graph_status.get("intake", "pending"),
            stage_events=[],
            input_payload=source_payload,
            output_payload={"source_count": len(state.sources)},
            input_summary=f"{len(state.sources)} submitted source(s)",
            output_summary=f"{len(state.sources)} source(s) accepted",
        ),
        _step(
            step_id="planning",
            label="Planner",
            status=graph_status.get("planning", "pending"),
            stage_events=_stage_events(state.llm_trace, "planning"),
            input_payload={"question": state.question, "sources": source_payload},
            output_payload=[item.model_dump(mode="json") for item in state.research_plan],
            input_summary=state.question[:220],
            output_summary=f"{len(state.research_plan)} sub-question(s)",
        ),
        _step(
            step_id="retrieval",
            label="Retrieval",
            status=graph_status.get("retrieval", "pending"),
            stage_events=_stage_events(state.llm_trace, "retrieval"),
            input_payload=[item.model_dump(mode="json") for item in state.research_plan],
            output_payload=state.retrieval_report.model_dump(mode="json") if state.retrieval_report else {},
            input_summary=f"{len(state.research_plan)} sub-question(s)",
            output_summary=(
                f"{state.retrieval_report.selected_chunk_count}/{state.retrieval_report.chunk_count} chunk(s) selected"
                if state.retrieval_report
                else "No retrieval report"
            ),
        ),
        _step(
            step_id="evidence",
            label="Evidence Assembly",
            status=graph_status.get("evidence", "pending"),
            stage_events=_stage_events(state.llm_trace, "evidence_assembly"),
            input_payload=[item.model_dump(mode="json") for item in state.raw_extractions],
            output_payload=[item.model_dump(mode="json") for item in state.evidence_items],
            input_summary=f"{len(state.raw_extractions)} extraction(s)",
            output_summary=f"{len(state.evidence_items)} evidence item(s)",
        ),
        _step(
            step_id="review",
            label="Review Gate",
            status=graph_status.get("review", "pending"),
            stage_events=[],
            input_payload=[item.model_dump(mode="json") for item in state.conflicts],
            output_payload=state.review_decision.model_dump(mode="json") if state.review_decision else {},
            input_summary=f"{len(state.conflicts)} conflict(s)",
            output_summary=state.review_stage,
            policy_outcomes=[f"{conflict.id}:{conflict.resolution}" for conflict in state.conflicts],
        ),
        _step(
            step_id="generation",
            label="Constrained Generation",
            status=graph_status.get("generation", "pending"),
            stage_events=_stage_events(state.llm_trace, "generation"),
            input_payload={"approved_evidence_ids": state.approved_evidence_ids, "outline": state.outline.model_dump(mode="json") if state.outline else {}},
            output_payload=[item.model_dump(mode="json") for item in state.section_drafts],
            input_summary=f"{len(state.approved_evidence_ids)} approved evidence item(s)",
            output_summary=f"{len(state.section_drafts)} section draft(s)",
            cited_evidence_ids=cited_ids,
        ),
        _step(
            step_id="export",
            label="Citation Gate + Export",
            status=graph_status.get("export", "pending"),
            stage_events=_stage_events(state.llm_trace, "export"),
            input_payload={"memo_draft": state.memo_draft, "approved_evidence_ids": state.approved_evidence_ids},
            output_payload=state.final_memo.model_dump(mode="json") if state.final_memo else {},
            input_summary=f"{len(state.citation_issues)} citation issue(s)",
            output_summary="Artifact ready" if state.final_memo else state.error or "No artifact",
            cited_evidence_ids=cited_ids,
            error_snapshot=state.error,
        ),
    ]
    fallback_count = sum(1 for step in steps if step.fallback_used)
    replay_payload = {
        "question": state.question,
        "sources": source_payload,
        "steps": [{"step_id": step.step_id, "input_hash": step.input_hash, "output_hash": step.output_hash} for step in steps],
        "provider_model": state.provider_model,
        "provider_profile": state.provider_profile,
    }
    return FlightRecorderReport(
        run_id=state.run_id,
        question_hash=_hash_payload(state.question),
        source_hash=_hash_payload(source_payload),
        replay_fingerprint=_hash_payload(replay_payload),
        final_status=state.status,
        steps=steps,
        summary={
            "step_count": len(steps),
            "fallback_step_count": fallback_count,
            "cited_evidence_count": len(cited_ids),
            "trace_health": trace_summary["health"],
            "provider_tokens": trace_summary["total_tokens"],
            "estimated_cost_usd": trace_summary["estimated_cost_usd"],
        },
    )
