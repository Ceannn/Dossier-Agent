from __future__ import annotations

from dossier_agent.debate.schemas import ClaimForDebate, DebateArgument, EvidenceForDebate


class BullAgent:
    role = "bull"

    def argue(
        self,
        *,
        run_id: str,
        round_id: int,
        claim: ClaimForDebate,
        approved_evidence: list[EvidenceForDebate],
        bear_arguments: list[DebateArgument] | None = None,
    ) -> DebateArgument:
        evidence = _cited_evidence(claim, approved_evidence)
        if not evidence:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="bull",
                claim_id=claim.claim_id,
                stance="support" if round_id == 1 else "rebuttal",
                verdict="needs_more_evidence",
                argument="No approved evidence cited by the claim is available for a supporting argument.",
                evidence_ids=[],
                confidence_delta=-0.1,
                issue_tags=["needs_more_evidence"],
                repair_action="request_more_evidence",
            )
        metric_match = claim.claim_type == "financial" and any(item.metric_family and item.metric_family in claim.claim_text.lower().replace(" ", "_") for item in evidence)
        official = any(item.source_type.lower() in {"sec", "sec_10k", "sec_companyfacts", "official", "openfda", "bls", "world_bank", "macro"} or item.trust_level >= 0.9 for item in evidence)
        delta = 0.05 + (0.1 if metric_match else 0.0) + (0.1 if official else 0.0)
        verdict = "supported" if metric_match or official or _text_overlap(claim, evidence) >= 1 else "weakly_supported"
        return DebateArgument(
            run_id=run_id,
            round_id=round_id,
            agent_role="bull",
            claim_id=claim.claim_id,
            stance="support" if round_id == 1 else "rebuttal",
            verdict=verdict,
            argument=_argument_text(claim, evidence, bear_arguments),
            evidence_ids=[item.evidence_id for item in evidence],
            confidence_delta=round(delta, 3),
            issue_tags=["strong_support"] if verdict == "supported" else ["weak_support"],
            repair_action="none" if verdict == "supported" else "downgrade_confidence",
        )


def _cited_evidence(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> list[EvidenceForDebate]:
    by_id = {item.evidence_id: item for item in evidence}
    return [by_id[evidence_id] for evidence_id in claim.citation_ids if evidence_id in by_id]


def _text_overlap(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> int:
    claim_tokens = set(claim.claim_text.lower().replace("'s", "").split())
    evidence_tokens = set(" ".join(f"{item.summary} {item.quote}" for item in evidence).lower().replace("'s", "").split())
    return len((claim_tokens & evidence_tokens) - {"the", "and", "for", "with", "risk"})


def _argument_text(claim: ClaimForDebate, evidence: list[EvidenceForDebate], bear_arguments: list[DebateArgument] | None) -> str:
    base = f"The claim is supported by approved evidence: {', '.join(item.evidence_id for item in evidence)}."
    if bear_arguments:
        challenges = [argument.argument for argument in bear_arguments if argument.claim_id == claim.claim_id]
        if challenges:
            return base + " Bull rebuttal: the supporting evidence still bounds the claim if wording stays close to the cited source."
    return base
