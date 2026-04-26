from __future__ import annotations

import re

from dossier_agent.models import (
    AlignmentCheck,
    AlignmentEvalResult,
    EvidenceItem,
    SourceReliabilityEvalResult,
    TemporalEvalResult,
)
from dossier_agent.services.analysis import assess_source_reliability, build_temporal_flag
from dossier_agent.services.llm import LLMClient
from dossier_agent.services.memo import extract_citation_ids, split_paragraphs


def strip_citation_markers(text: str) -> str:
    return re.sub(r"\s*\[E\d+\]", "", text).strip()


def extract_claim_citation_pairs(markdown: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for paragraph in split_paragraphs(markdown):
        if paragraph.startswith("#"):
            continue
        citation_ids = extract_citation_ids(paragraph)
        if not citation_ids:
            continue
        claim = strip_citation_markers(paragraph)
        if not claim:
            continue
        for citation_id in citation_ids:
            pairs.append((claim, citation_id))
    return pairs


def eval_claim_evidence_alignment(
    markdown: str,
    evidence_items: list[EvidenceItem],
    llm: LLMClient,
) -> AlignmentEvalResult:
    item_map = {item.id: item for item in evidence_items}
    details: list[AlignmentCheck] = []

    for claim, citation_id in extract_claim_citation_pairs(markdown):
        evidence = item_map.get(citation_id)
        if evidence is None:
            continue
        details.append(llm.judge_alignment(claim, evidence))

    fully_supported = len([detail for detail in details if detail.alignment == "fully_supported"])
    partially_supported = len([detail for detail in details if detail.alignment == "partially_supported"])
    not_supported = len([detail for detail in details if detail.alignment == "not_supported"])
    total_checked = len(details)

    return AlignmentEvalResult(
        total_checked=total_checked,
        fully_supported=fully_supported,
        partially_supported=partially_supported,
        not_supported=not_supported,
        full_support_rate=fully_supported / total_checked if total_checked else 0.0,
        details=details,
    )


def eval_source_reliability(evidence_items: list[EvidenceItem]) -> SourceReliabilityEvalResult:
    by_source: dict[str, tuple[EvidenceItem, list[str]]] = {}
    for item in evidence_items:
        if item.source.uri not in by_source:
            by_source[item.source.uri] = (item, [])
        by_source[item.source.uri][1].append(item.id)

    details = [
        assess_source_reliability(item.source, cited_ids)
        for item, cited_ids in by_source.values()
    ]

    return SourceReliabilityEvalResult(
        total_sources=len(details),
        primary_sources=len([detail for detail in details if detail.reliability_label == "primary"]),
        secondary_sources=len([detail for detail in details if detail.reliability_label == "secondary"]),
        commentary_sources=len([detail for detail in details if detail.reliability_label == "commentary"]),
        unknown_sources=len([detail for detail in details if detail.reliability_label == "unknown"]),
        details=details,
    )


def eval_temporal_consistency(evidence_items: list[EvidenceItem]) -> TemporalEvalResult:
    details = [build_temporal_flag(item) for item in evidence_items]
    future_looking_count = len([detail for detail in details if detail.is_future_looking])
    stale_risk_count = len([detail for detail in details if detail.is_stale_risk])
    mixed_temporal_signals = future_looking_count > 0 and stale_risk_count > 0

    return TemporalEvalResult(
        total_checked=len(details),
        future_looking_count=future_looking_count,
        stale_risk_count=stale_risk_count,
        mixed_temporal_signals=mixed_temporal_signals,
        details=details,
    )
