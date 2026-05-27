from __future__ import annotations

import re

from dossier_agent.agents.schemas import Claim, ReviewerCritique
from dossier_agent.models import EvidenceItem, RunState


class BearReviewer:
    role = "bear"

    def review(self, state: RunState, claim: Claim) -> ReviewerCritique:
        evidence = _approved_evidence_for_claim(state, claim)
        text = claim.claim_text.lower()
        if _has_period_mismatch(evidence, text) or _has_direction_overclaim(evidence, text):
            return ReviewerCritique(
                run_id=state.run_id,
                agent_role="bear",
                claim_id=claim.claim_id,
                verdict="weakly_supported",
                evidence_ids=[item.id for item in evidence[:2]],
                critique="The claim appears to overstate or mismatch the cited approved evidence.",
                confidence_delta=-0.2,
                repair_action="rewrite_section",
            )
        if not evidence:
            return ReviewerCritique(
                run_id=state.run_id,
                agent_role="bear",
                claim_id=claim.claim_id,
                verdict="needs_more_evidence",
                evidence_ids=[],
                critique="The bearish review cannot verify this claim from approved evidence.",
                confidence_delta=-0.2,
                repair_action="request_more_evidence",
            )
        return ReviewerCritique(
            run_id=state.run_id,
            agent_role="bear",
            claim_id=claim.claim_id,
            verdict="supported",
            evidence_ids=[item.id for item in evidence[:2]],
            critique="No material overclaim, period mismatch, or contrary approved evidence was found.",
            confidence_delta=0.0,
            repair_action="none",
        )


def _approved_evidence_for_claim(state: RunState, claim: Claim) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    by_id = {item.id: item for item in state.evidence_items if item.id in approved and item.status == "active"}
    return [by_id[evidence_id] for evidence_id in claim.citation_ids if evidence_id in by_id]


def _has_period_mismatch(evidence: list[EvidenceItem], claim_text: str) -> bool:
    claim_years = set(re.findall(r"\b(19\d{2}|20\d{2})\b", claim_text))
    if not claim_years or not evidence:
        return False
    evidence_years = set()
    for item in evidence:
        evidence_years |= set(re.findall(r"\b(19\d{2}|20\d{2})\b", f"{item.claim} {item.verbatim}"))
    return bool(evidence_years and claim_years.isdisjoint(evidence_years))


def _has_direction_overclaim(evidence: list[EvidenceItem], claim_text: str) -> bool:
    if not evidence:
        return False
    positive = any(term in claim_text for term in ("improved", "increased", "strong", "growth"))
    negative = any(term in claim_text for term in ("declined", "deteriorated", "risk increased", "negative"))
    evidence_text = " ".join(f"{item.claim} {item.verbatim}".lower() for item in evidence)
    evidence_positive = any(term in evidence_text for term in ("improved", "increased", "strong", "growth"))
    evidence_negative = any(term in evidence_text for term in ("declined", "deteriorated", "pressure", "negative"))
    return (positive and evidence_negative and not evidence_positive) or (negative and evidence_positive and not evidence_negative)
