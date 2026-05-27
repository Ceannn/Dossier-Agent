from __future__ import annotations

import re
from dataclasses import dataclass

from dossier_agent.models import EvidenceItem, RunState


@dataclass(frozen=True)
class PackedEvidence:
    evidence_id: str
    section_id: str
    source_uri: str
    text: str
    token_estimate: int
    rank_score: float


def pack_approved_evidence_by_section(
    state: RunState,
    *,
    section_budget_tokens: int = 700,
    max_items_per_section: int = 6,
) -> dict[str, list[dict[str, object]]]:
    approved_ids = set(state.approved_evidence_ids)
    approved = [item for item in state.evidence_items if item.id in approved_ids and item.status == "active"]
    if not approved:
        return {}

    if state.outline:
        section_map = {section.id: section.relevant_evidence_ids for section in state.outline.sections}
    else:
        section_map = {"SEC1": [item.id for item in approved]}

    packed: dict[str, list[dict[str, object]]] = {}
    for section_id, evidence_ids in section_map.items():
        candidates = [item for item in approved if item.id in set(evidence_ids)]
        if not candidates and section_id == "SEC1":
            candidates = approved
        selected = _select_for_budget(candidates, section_budget_tokens, max_items_per_section)
        packed[section_id] = [
            {
                "evidence_id": item.evidence_id,
                "source_uri": item.source_uri,
                "text": item.text,
                "token_estimate": item.token_estimate,
                "rank_score": round(item.rank_score, 4),
            }
            for item in selected
        ]
    return packed


def _select_for_budget(items: list[EvidenceItem], budget: int, max_items: int) -> list[PackedEvidence]:
    scored = sorted((_score_item(item, index) for index, item in enumerate(items)), key=lambda item: item.rank_score, reverse=True)
    selected: list[PackedEvidence] = []
    used_tokens = 0
    seen_sources: set[str] = set()
    for item in scored:
        diversity_bonus = 0.08 if item.source_uri not in seen_sources else 0.0
        adjusted = PackedEvidence(
            evidence_id=item.evidence_id,
            section_id=item.section_id,
            source_uri=item.source_uri,
            text=item.text,
            token_estimate=item.token_estimate,
            rank_score=item.rank_score + diversity_bonus,
        )
        if used_tokens + adjusted.token_estimate > budget and selected:
            continue
        selected.append(adjusted)
        used_tokens += adjusted.token_estimate
        seen_sources.add(adjusted.source_uri)
        if len(selected) >= max_items:
            break
    selected.sort(key=lambda item: item.rank_score, reverse=True)
    return selected


def _score_item(item: EvidenceItem, index: int) -> PackedEvidence:
    text = f"{item.claim} {item.verbatim}".strip()
    token_estimate = max(1, len(text.split()))
    source_uri = item.source.uri
    official = bool(item.metadata.get("official_source")) or any(marker in source_uri.lower() for marker in ("sec://", "official://", "bls", "worldbank", "world_bank"))
    source_score = 0.45 if official else 0.2
    confidence_score = min(max(item.confidence, 0.0), 1.0) * 0.25
    year_score = _freshness_score(text) * 0.18
    review_score = 0.12 if item.review_status == "approved" else 0.0
    tie_break = max(0.0, 0.05 - index * 0.002)
    return PackedEvidence(
        evidence_id=item.id,
        section_id=item.sub_question_id or "SEC1",
        source_uri=source_uri,
        text=f"[{item.id}] {item.claim}\nQuote: {item.verbatim}",
        token_estimate=token_estimate,
        rank_score=source_score + confidence_score + year_score + review_score + tie_break,
    )


def _freshness_score(text: str) -> float:
    years = [int(year) for year in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    if not years:
        return 0.35
    return min(1.0, max(0.0, (max(years) - 2018) / 8.0))


def context_pack_summary(state: RunState) -> dict[str, object]:
    packed = pack_approved_evidence_by_section(state)
    return {
        "section_count": len(packed),
        "packed_evidence_count": sum(len(items) for items in packed.values()),
        "sections": {section_id: [item["evidence_id"] for item in items] for section_id, items in packed.items()},
    }
