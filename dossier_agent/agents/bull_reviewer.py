from __future__ import annotations

from dossier_agent.agents.schemas import Claim, ReviewerCritique
from dossier_agent.models import EvidenceItem, RunState


class BullReviewer:
    role = "bull"

    def review(self, state: RunState, claim: Claim) -> ReviewerCritique:
        evidence = _approved_evidence_for_claim(state, claim)
        if evidence:
            return ReviewerCritique(
                run_id=state.run_id,
                agent_role="bull",
                claim_id=claim.claim_id,
                verdict="supported",
                evidence_ids=[item.id for item in evidence[:2]],
                critique="The claim has support in approved evidence; no new facts were introduced.",
                confidence_delta=0.1,
                repair_action="none",
            )
        return ReviewerCritique(
            run_id=state.run_id,
            agent_role="bull",
            claim_id=claim.claim_id,
            verdict="needs_more_evidence",
            evidence_ids=[],
            critique="No approved evidence is available to support an upside interpretation of this claim.",
            confidence_delta=-0.1,
            repair_action="request_more_evidence",
        )


def _approved_evidence_for_claim(state: RunState, claim: Claim) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    by_id = {item.id: item for item in state.evidence_items if item.id in approved and item.status == "active"}
    cited = [by_id[evidence_id] for evidence_id in claim.citation_ids if evidence_id in by_id]
    if cited:
        return cited
    claim_tokens = set(claim.claim_text.lower().split())
    return [
        item
        for item in by_id.values()
        if claim_tokens & set(f"{item.claim} {item.verbatim}".lower().split())
    ][:2]
