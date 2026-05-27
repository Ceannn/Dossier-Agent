from __future__ import annotations

from collections import defaultdict

from dossier_agent.debate.schemas import ClaimDebateVerdict, ClaimForDebate, DebateArgument


class JudgeAggregator:
    def aggregate(self, claims: list[ClaimForDebate], arguments: list[DebateArgument]) -> list[ClaimDebateVerdict]:
        by_claim: dict[str, list[DebateArgument]] = defaultdict(list)
        for argument in arguments:
            by_claim[argument.claim_id].append(argument)
        return [self._verdict_for_claim(claim, by_claim.get(claim.claim_id, [])) for claim in claims]

    def _verdict_for_claim(self, claim: ClaimForDebate, arguments: list[DebateArgument]) -> ClaimDebateVerdict:
        final = _final_verdict(arguments)
        action = _repair_action(final, claim, arguments)
        blocking = _blocking(final, claim, arguments)
        delta = max(-1.0, min(1.0, sum(argument.confidence_delta for argument in arguments)))
        supporting_ids = sorted({evidence_id for argument in arguments if argument.agent_role == "bull" for evidence_id in argument.evidence_ids})
        challenging_ids = sorted({evidence_id for argument in arguments if argument.agent_role == "bear" for evidence_id in argument.evidence_ids})
        return ClaimDebateVerdict(
            claim_id=claim.claim_id,
            final_verdict=final,  # type: ignore[arg-type]
            final_confidence_delta=round(delta, 3),
            blocking=blocking,
            reasons=[argument.argument for argument in arguments],
            supporting_evidence_ids=supporting_ids,
            challenging_evidence_ids=challenging_ids,
            repair_action=action,  # type: ignore[arg-type]
        )


def _final_verdict(arguments: list[DebateArgument]) -> str:
    if any("phantom_citation" in argument.issue_tags for argument in arguments):
        return "contradicted"
    if any("unapproved_citation" in argument.issue_tags for argument in arguments):
        return "unsupported"
    if any(argument.agent_role == "bear" and argument.verdict == "contradicted" for argument in arguments):
        return "contradicted"
    if any(argument.agent_role == "audit" and argument.verdict == "unsupported" for argument in arguments):
        return "unsupported"
    bull_supported = any(argument.agent_role == "bull" and argument.verdict == "supported" for argument in arguments)
    audit_supported = any(argument.agent_role == "audit" and argument.verdict == "supported" for argument in arguments)
    bear_challenge = any(argument.agent_role == "bear" and argument.verdict in {"weakly_supported", "needs_more_evidence"} for argument in arguments)
    if bear_challenge and bull_supported:
        return "weakly_supported"
    if bull_supported and audit_supported and not bear_challenge:
        return "supported"
    if any(argument.verdict == "needs_more_evidence" for argument in arguments):
        return "needs_more_evidence"
    return "weakly_supported"


def _repair_action(final: str, claim: ClaimForDebate, arguments: list[DebateArgument]) -> str:
    if final == "supported":
        return "none"
    if final == "weakly_supported":
        if any(argument.repair_action == "rewrite_section" for argument in arguments):
            return "rewrite_section"
        return "downgrade_confidence"
    if final == "needs_more_evidence":
        return "request_more_evidence"
    if final == "unsupported":
        if claim.claim_type in {"financial", "regulatory"}:
            return "request_more_evidence"
        return "remove_claim"
    if final == "contradicted":
        return "block_publish"
    return "downgrade_confidence"


def _blocking(final: str, claim: ClaimForDebate, arguments: list[DebateArgument]) -> bool:
    if any("phantom_citation" in argument.issue_tags or "unapproved_citation" in argument.issue_tags for argument in arguments):
        return True
    if final == "contradicted" and claim.claim_type in {"financial", "regulatory", "general", "risk_factor"}:
        return True
    if final == "unsupported" and claim.claim_type in {"financial", "regulatory"}:
        return True
    return any("metric_mismatch" in argument.issue_tags and claim.claim_type == "financial" for argument in arguments)
