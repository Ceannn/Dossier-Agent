from __future__ import annotations

from dossier_agent.agents.schemas import Claim, ReviewerCritique
from dossier_agent.models import RunState


class AuditReviewer:
    role = "audit"

    def review(self, state: RunState, claim: Claim) -> ReviewerCritique:
        approved = set(state.approved_evidence_ids)
        all_ids = {item.id for item in state.evidence_items}
        if not claim.citation_ids:
            return self._unsupported(state, claim, "The claim has no citation.", "request_more_evidence")
        phantom = [citation_id for citation_id in claim.citation_ids if citation_id not in all_ids]
        if phantom:
            return self._unsupported(state, claim, f"Phantom citation(s): {', '.join(phantom)}.", "block_publish")
        unapproved = [citation_id for citation_id in claim.citation_ids if citation_id not in approved]
        if unapproved:
            return self._unsupported(state, claim, f"Citation(s) are not approved: {', '.join(unapproved)}.", "request_more_evidence")
        return ReviewerCritique(
            run_id=state.run_id,
            agent_role="audit",
            claim_id=claim.claim_id,
            verdict="supported",
            evidence_ids=list(claim.citation_ids),
            critique="All citations exist and are approved evidence.",
            confidence_delta=0.05,
            repair_action="none",
        )

    def _unsupported(self, state: RunState, claim: Claim, critique: str, action: str) -> ReviewerCritique:
        return ReviewerCritique(
            run_id=state.run_id,
            agent_role="audit",
            claim_id=claim.claim_id,
            verdict="unsupported",
            evidence_ids=[citation_id for citation_id in claim.citation_ids if citation_id in set(state.approved_evidence_ids)],
            critique=critique,
            confidence_delta=-0.5,
            repair_action=action,  # type: ignore[arg-type]
        )
