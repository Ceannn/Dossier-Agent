from __future__ import annotations

import re
from collections.abc import Callable
from time import perf_counter

from dossier_agent.models import EvidenceItem, MemoOutline, OutlineSection, RawExtraction
from dossier_agent.services.llm import LLMClient


def _first_sentence(text: str) -> str:
    match = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)
    return match[0].strip()


def _deterministic_items(extraction: RawExtraction) -> list[dict[str, str]]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", extraction.content.strip())
        if sentence.strip()
    ]
    candidates: list[dict[str, str]] = []
    for sentence in sentences:
        if len(sentence) < 25:
            continue
        if not re.search(
            (
                r"\d|risk|margin|revenue|growth|competitive|pressure|retention|product|"
                r"renewal|renewals|weakened|concentration|customer|customers|account|accounts|diligence"
            ),
            sentence,
            re.IGNORECASE,
        ):
            continue
        candidates.append({"claim": sentence, "verbatim": sentence})
    return candidates[:3]


def structure_evidence(
    raw_extractions: list[RawExtraction],
    llm: LLMClient,
    trace: Callable[[dict], None] | None = None,
) -> list[EvidenceItem]:
    evidence_items: list[EvidenceItem] = []
    counter = 1
    for extraction in raw_extractions:
        candidate_items = _deterministic_items(extraction)
        if not candidate_items:
            started = perf_counter()
            try:
                candidate_items = llm.structure_extraction(extraction.content, extraction.sub_question_id)
                if trace is not None:
                    trace(
                        {
                            "stage": "evidence_assembly",
                            "operation": "structure_extraction",
                            "status": "success",
                            "duration_ms": (perf_counter() - started) * 1000,
                            "detail": f"Structured extraction {extraction.id}.",
                            "metadata": {
                                "raw_extraction_id": extraction.id,
                                "sub_question_id": extraction.sub_question_id,
                                "item_count": len(candidate_items),
                            },
                        }
                    )
            except Exception:
                if trace is not None:
                    trace(
                        {
                            "stage": "evidence_assembly",
                            "operation": "structure_extraction",
                            "status": "fallback",
                            "duration_ms": (perf_counter() - started) * 1000,
                            "detail": f"Structured extraction failed for {extraction.id}; using deterministic fallback.",
                            "fallback_used": True,
                            "metadata": {
                                "raw_extraction_id": extraction.id,
                                "sub_question_id": extraction.sub_question_id,
                            },
                        }
                    )
                candidate_items = []
        if not candidate_items:
            candidate_items = [{"claim": _first_sentence(extraction.content), "verbatim": extraction.content}]
        for item in candidate_items:
            verbatim = item.get("verbatim", "").strip()
            claim = item.get("claim", "").strip()
            if not claim:
                continue
            if not verbatim or verbatim not in extraction.content:
                verbatim = extraction.content
            evidence_items.append(
                EvidenceItem(
                    id=f"E{counter}",
                    claim=claim,
                    verbatim=verbatim,
                    source=extraction.source,
                    sub_question_id=extraction.sub_question_id,
                    raw_extraction_id=extraction.id,
                    source_chunk_id=extraction.source_chunk_id,
                )
            )
            counter += 1
    return evidence_items


def _ordered_unique(item_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item_id in item_ids:
        if item_id in seen:
            continue
        seen.add(item_id)
        ordered.append(item_id)
    return ordered


def _matches_any(text: str, keywords: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _group_evidence_for_outline(evidence_items: list[EvidenceItem]) -> dict[str, list[str]]:
    groups = {
        "performance": [],
        "quality": [],
        "risk": [],
    }
    performance_keywords = ("revenue", "growth", "margin", "operating", "financial")
    quality_keywords = (
        "renewal",
        "retention",
        "durable",
        "installed base",
        "adoption",
        "product",
        "workflow automation",
        "positioning",
    )
    risk_keywords = (
        "risk",
        "pressure",
        "concentration",
        "competitor",
        "crowded",
        "flat",
        "persist",
        "overstates",
        "excluded",
        "warning",
        "warned",
    )

    for item in evidence_items:
        claim = item.claim.lower()
        is_risk = _matches_any(claim, risk_keywords) or "may not persist" in claim
        if _matches_any(claim, performance_keywords) and "flat" not in claim and not is_risk:
            groups["performance"].append(item.id)
        if _matches_any(claim, quality_keywords):
            groups["quality"].append(item.id)
        if is_risk:
            groups["risk"].append(item.id)

    if not groups["performance"]:
        groups["performance"] = [item.id for item in evidence_items[:3]]
    if not groups["quality"]:
        groups["quality"] = [item.id for item in evidence_items[2:5]]
    if not groups["risk"]:
        groups["risk"] = [item.id for item in evidence_items[-3:]]

    return {key: _ordered_unique(value) for key, value in groups.items()}


def build_outline(question: str, evidence_items: list[EvidenceItem], subquestions: list) -> MemoOutline:
    grouped = _group_evidence_for_outline(evidence_items)
    executive_ids = _ordered_unique(
        grouped["performance"][:2] + grouped["risk"][:1] + grouped["quality"][:1]
    )[:4]
    recommendation_ids = _ordered_unique(
        grouped["performance"][:2] + grouped["quality"][:2] + grouped["risk"][:2]
    )[:6]

    sections: list[OutlineSection] = [
        OutlineSection(
            id="SEC1",
            title="Executive Summary",
            description=f"Summarize the current evidence-based answer to: {question}",
            relevant_evidence_ids=executive_ids or [item.id for item in evidence_items[:3]],
            order=1,
        ),
        OutlineSection(
            id="SEC2",
            title="Reported Performance",
            description="Assess the reported financial and operating performance in the provided source pack.",
            relevant_evidence_ids=grouped["performance"],
            order=2,
        ),
        OutlineSection(
            id="SEC3",
            title="Quality of Growth and Durability",
            description=(
                "Assess whether the reported momentum appears durable based on retention, demand quality, "
                "product momentum, and other supporting signals."
            ),
            relevant_evidence_ids=grouped["quality"],
            order=3,
        ),
        OutlineSection(
            id="SEC4",
            title="Key Risks and Counterpoints",
            description="Surface material risks, conflicting interpretations, and reasons the headline story may be overstated.",
            relevant_evidence_ids=grouped["risk"],
            order=4,
        ),
        OutlineSection(
            id="SEC5",
            title="Recommendation",
            description="State the decision recommendation, its supporting case, and the principal conditions or risks.",
            relevant_evidence_ids=recommendation_ids or [item.id for item in evidence_items[-3:]],
            order=5,
        ),
    ]
    return MemoOutline(sections=sections)
