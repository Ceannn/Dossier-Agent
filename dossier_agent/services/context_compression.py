from __future__ import annotations

from dossier_agent.models import ContextCompressionReport, ContextCompressionStage, RunState
from dossier_agent.services.memo import extract_citation_ids


def _ratio(raw_chars: int, stage_chars: int) -> float:
    if raw_chars <= 0:
        return 0.0
    return round(stage_chars / raw_chars, 4)


def _stage(raw_chars: int, stage: str, char_count: int, item_count: int, notes: str = "") -> ContextCompressionStage:
    return ContextCompressionStage(
        stage=stage,
        char_count=char_count,
        item_count=item_count,
        compression_ratio_from_raw=_ratio(raw_chars, char_count),
        notes=notes,
    )


def build_context_compression_report(state: RunState) -> ContextCompressionReport:
    raw_chars = sum(len(source.content) for source in state.sources)
    loaded_chars = sum(len(chunk.text) for chunk in state.retrieval_report.chunks) if state.retrieval_report else raw_chars
    selected_chunk_ids = {
        candidate.chunk_id
        for candidates in (state.retrieval_report.candidates_by_subquestion.values() if state.retrieval_report else [])
        for candidate in candidates
        if candidate.selected
    }
    selected_chars = (
        sum(len(chunk.text) for chunk in state.retrieval_report.chunks if chunk.chunk_id in selected_chunk_ids)
        if state.retrieval_report and selected_chunk_ids
        else loaded_chars
    )
    extraction_chars = sum(len(item.content) for item in state.raw_extractions)
    evidence_chars = sum(len(item.claim) + len(item.verbatim) for item in state.evidence_items if item.status == "active")
    approved_items = [item for item in state.evidence_items if item.id in state.approved_evidence_ids]
    approved_chars = sum(len(item.claim) + len(item.verbatim) for item in approved_items)
    section_prompt_chars = 0
    if state.outline:
        relevant_ids = {evidence_id for section in state.outline.sections for evidence_id in section.relevant_evidence_ids}
        section_prompt_chars = sum(
            len(item.claim) + len(item.verbatim)
            for item in approved_items
            if item.id in relevant_ids
        )
    final_prompt_chars = section_prompt_chars or approved_chars or evidence_chars
    cited_ids = set(extract_citation_ids(state.memo_draft or (state.final_memo.markdown if state.final_memo else "")))
    active_ids = {item.id for item in state.evidence_items if item.status == "active"}
    approved_ids = set(state.approved_evidence_ids)
    evidence_retention_rate = round((len(approved_ids) / len(active_ids)) * 100.0, 2) if active_ids else 0.0
    citation_coverage_rate = round((len(cited_ids & approved_ids) / len(approved_ids)) * 100.0, 2) if approved_ids else 0.0
    stages = [
        _stage(raw_chars, "raw_sources", raw_chars, len(state.sources), "Submitted source payloads."),
        _stage(raw_chars, "loaded_chunks", loaded_chars, len(state.retrieval_report.chunks) if state.retrieval_report else len(state.sources), "Readable loaded chunks."),
        _stage(raw_chars, "selected_chunks", selected_chars, len(selected_chunk_ids) if selected_chunk_ids else 0, "Retrieval-selected chunks."),
        _stage(raw_chars, "raw_extractions", extraction_chars, len(state.raw_extractions), "Extraction paragraphs promoted from selected context."),
        _stage(raw_chars, "evidence_items", evidence_chars, len(state.evidence_items), "Structured evidence claims plus verbatim spans."),
        _stage(raw_chars, "approved_evidence", approved_chars, len(approved_items), "Human-approved evidence available to generation."),
        _stage(raw_chars, "section_prompt_pack", final_prompt_chars, len(approved_items), "Approximate section-local generation context."),
    ]
    dropped_source_count = max(0, len(state.sources) - len({item.source.uri for item in state.evidence_items}))
    return ContextCompressionReport(
        run_id=state.run_id,
        raw_chars=raw_chars,
        final_prompt_chars=final_prompt_chars,
        compression_ratio_raw_to_prompt=_ratio(raw_chars, final_prompt_chars),
        evidence_retention_rate=evidence_retention_rate,
        citation_coverage_rate=citation_coverage_rate,
        stages=stages,
        dropped_source_count=dropped_source_count,
        summary={
            "active_evidence_count": len(active_ids),
            "approved_evidence_count": len(approved_ids),
            "cited_evidence_count": len(cited_ids),
            "retrieval_mode": state.retrieval_report.mode if state.retrieval_report else "none",
        },
    )
