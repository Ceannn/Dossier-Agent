from __future__ import annotations

from collections import defaultdict

from dossier_agent.agents.schemas import AggregatedVerdict, Claim, ReviewerCritique


def aggregate_critiques(claims: list[Claim], critiques: list[ReviewerCritique]) -> list[AggregatedVerdict]:
    by_claim: dict[str, list[ReviewerCritique]] = defaultdict(list)
    claim_by_id = {claim.claim_id: claim for claim in claims}
    for critique in critiques:
        by_claim[critique.claim_id].append(critique)

    verdicts: list[AggregatedVerdict] = []
    for claim in claims:
        votes = by_claim.get(claim.claim_id, [])
        final_verdict = _final_verdict(votes)
        repair_action = _repair_action(final_verdict, claim, votes)
        blocking = _blocking(final_verdict, claim, votes)
        verdicts.append(
            AggregatedVerdict(
                claim_id=claim.claim_id,
                final_verdict=final_verdict,  # type: ignore[arg-type]
                confidence_delta=round(sum(vote.confidence_delta for vote in votes), 3),
                repair_action=repair_action,  # type: ignore[arg-type]
                blocking=blocking,
                reasons=[vote.critique for vote in votes],
                reviewer_votes=votes,
            )
        )
    for claim_id, votes in by_claim.items():
        if claim_id in claim_by_id:
            continue
        final_verdict = _final_verdict(votes)
        verdicts.append(
            AggregatedVerdict(
                claim_id=claim_id,
                final_verdict=final_verdict,  # type: ignore[arg-type]
                confidence_delta=round(sum(vote.confidence_delta for vote in votes), 3),
                repair_action="request_more_evidence",
                blocking=final_verdict in {"unsupported", "contradicted"},
                reasons=[vote.critique for vote in votes],
                reviewer_votes=votes,
            )
        )
    return verdicts


def _final_verdict(votes: list[ReviewerCritique]) -> str:
    if any(vote.agent_role == "audit" and vote.verdict == "unsupported" for vote in votes):
        return "unsupported"
    if any(vote.verdict == "contradicted" for vote in votes):
        return "contradicted"
    audit = next((vote for vote in votes if vote.agent_role == "audit"), None)
    bear = next((vote for vote in votes if vote.agent_role == "bear"), None)
    bull = next((vote for vote in votes if vote.agent_role == "bull"), None)
    if bear and bear.verdict == "weakly_supported" and (audit is None or audit.verdict != "supported"):
        return "weakly_supported"
    if bear and bear.verdict == "weakly_supported":
        return "weakly_supported"
    if bull and bull.verdict == "supported" and audit and audit.verdict == "supported":
        return "supported"
    if any(vote.verdict == "needs_more_evidence" for vote in votes):
        return "needs_more_evidence"
    return "weakly_supported"


def _repair_action(final_verdict: str, claim: Claim, votes: list[ReviewerCritique]) -> str:
    if final_verdict == "contradicted":
        return "block_publish"
    if final_verdict == "unsupported":
        if claim.claim_type in {"financial", "regulatory"}:
            return "request_more_evidence"
        return "remove_claim"
    if final_verdict == "needs_more_evidence":
        return "request_more_evidence"
    if final_verdict == "weakly_supported":
        if any(vote.repair_action == "rewrite_section" for vote in votes):
            return "rewrite_section"
        return "downgrade_confidence"
    return "none"


def _blocking(final_verdict: str, claim: Claim, votes: list[ReviewerCritique]) -> bool:
    if final_verdict == "contradicted":
        return True
    if final_verdict == "unsupported" and claim.claim_type in {"financial", "regulatory"}:
        return True
    return any("phantom citation" in vote.critique.lower() or "financial fact mismatch" in vote.critique.lower() for vote in votes)
