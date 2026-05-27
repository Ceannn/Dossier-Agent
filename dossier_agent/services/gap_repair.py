from __future__ import annotations

from time import perf_counter

from dossier_agent.models import GapRepairAttempt, RunState, SourceInput, ToolInvocationRecord
from dossier_agent.services.data_sources import DataSourceRegistry
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.tool_router import route_tools_for_gap


def run_gap_repair_round(
    state: RunState,
    registry: DataSourceRegistry,
    *,
    round_index: int = 1,
    official_sources_only: bool = True,
) -> tuple[list[SourceInput], GapRepairAttempt]:
    before = build_evidence_gap_report(state)
    trigger_gaps = [gap for gap in before.gaps if gap.severity in {"critical", "warning"}]
    attempt = GapRepairAttempt(round_index=round_index, triggered_gap_ids=[gap.gap_id for gap in trigger_gaps])
    new_sources: list[SourceInput] = []
    seen_signatures = {(source.label or "", source.content[:240]) for source in state.sources}

    for gap in trigger_gaps:
        for route in route_tools_for_gap(state, gap, official_sources_only=official_sources_only):
            tool_id = route["tool_id"]
            if route.get("skip_reason"):
                attempt.tool_invocations.append(
                    ToolInvocationRecord(
                        tool_id=tool_id,
                        status="skipped",
                        error=str(route["skip_reason"]),
                        metadata={"gap_id": gap.gap_id, "dimension": route.get("dimension")},
                    )
                )
                continue
            started = perf_counter()
            try:
                sources = registry.preview_tool(tool_id, route["config"])
                unique_sources: list[SourceInput] = []
                for source in sources:
                    signature = (source.label or "", source.content[:240])
                    if signature in seen_signatures:
                        continue
                    seen_signatures.add(signature)
                    metadata = dict(source.metadata)
                    metadata.setdefault("repair_round", round_index)
                    metadata.setdefault("repair_gap_id", gap.gap_id)
                    unique_sources.append(source.model_copy(update={"metadata": metadata}))
                new_sources.extend(unique_sources)
                attempt.tool_invocations.append(
                    ToolInvocationRecord(
                        tool_id=tool_id,
                        status="success",
                        duration_ms=(perf_counter() - started) * 1000,
                        source_count=len(unique_sources),
                        metadata={"gap_id": gap.gap_id, "dimension": route.get("dimension")},
                    )
                )
            except Exception as exc:
                attempt.tool_invocations.append(
                    ToolInvocationRecord(
                        tool_id=tool_id,
                        status="error",
                        duration_ms=(perf_counter() - started) * 1000,
                        error=str(exc),
                        metadata={"gap_id": gap.gap_id, "dimension": route.get("dimension")},
                    )
                )

    attempt.added_source_count = len(new_sources)
    return new_sources, attempt

