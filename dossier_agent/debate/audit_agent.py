from __future__ import annotations

from dossier_agent.debate.schemas import ClaimForDebate, DebateArgument, EvidenceForDebate


class AuditAgent:
    role = "audit"

    def argue(
        self,
        *,
        run_id: str,
        round_id: int,
        claim: ClaimForDebate,
        approved_evidence: list[EvidenceForDebate],
        peer_arguments: list[DebateArgument] | None = None,
    ) -> DebateArgument:
        approved_ids = {item.evidence_id for item in approved_evidence}
        if peer_arguments:
            illegal_ids = sorted({evidence_id for argument in peer_arguments for evidence_id in argument.evidence_ids if evidence_id not in approved_ids})
            if illegal_ids:
                return DebateArgument(
                    run_id=run_id,
                    round_id=round_id,
                    agent_role="audit",
                    claim_id=claim.claim_id,
                    stance="audit",
                    verdict="unsupported",
                    argument=f"Peer argument cited non-approved evidence id(s): {', '.join(illegal_ids)}.",
                    evidence_ids=[],
                    confidence_delta=-0.5,
                    issue_tags=["unapproved_citation"],
                    repair_action="block_publish",
                )
        if not claim.citation_ids:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="audit",
                claim_id=claim.claim_id,
                stance="audit",
                verdict="unsupported",
                argument="The claim has no citation.",
                evidence_ids=[],
                confidence_delta=-0.4,
                issue_tags=["needs_more_evidence"],
                repair_action="request_more_evidence",
            )
        phantom = [citation_id for citation_id in claim.citation_ids if citation_id not in approved_ids]
        if phantom:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="audit",
                claim_id=claim.claim_id,
                stance="audit",
                verdict="unsupported",
                argument=f"The claim cites phantom or unapproved evidence id(s): {', '.join(phantom)}.",
                evidence_ids=[],
                confidence_delta=-0.7,
                issue_tags=["phantom_citation"],
                repair_action="block_publish",
            )
        cited = [item for item in approved_evidence if item.evidence_id in set(claim.citation_ids)]
        if claim.claim_type == "financial" and not any(item.metric_family for item in cited):
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="audit",
                claim_id=claim.claim_id,
                stance="audit",
                verdict="needs_more_evidence",
                argument="The financial claim has approved citations but no financial metric evidence.",
                evidence_ids=claim.citation_ids,
                confidence_delta=-0.3,
                issue_tags=["needs_more_evidence"],
                repair_action="request_more_evidence",
            )
        if claim.claim_type == "forward_looking" and claim.initial_confidence > 0.75:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="audit",
                claim_id=claim.claim_id,
                stance="audit",
                verdict="weakly_supported",
                argument="Forward-looking claim should not be stated with high confidence.",
                evidence_ids=claim.citation_ids,
                confidence_delta=-0.2,
                issue_tags=["weak_support"],
                repair_action="downgrade_confidence",
            )
        return DebateArgument(
            run_id=run_id,
            round_id=round_id,
            agent_role="audit",
            claim_id=claim.claim_id,
            stance="audit",
            verdict="supported",
            argument="All cited evidence ids exist in approved evidence.",
            evidence_ids=claim.citation_ids,
            confidence_delta=0.05,
            issue_tags=[],
            repair_action="none",
        )
