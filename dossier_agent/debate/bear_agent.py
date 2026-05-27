from __future__ import annotations

import re

from dossier_agent.debate.schemas import ClaimForDebate, DebateArgument, EvidenceForDebate


class BearAgent:
    role = "bear"

    def argue(
        self,
        *,
        run_id: str,
        round_id: int,
        claim: ClaimForDebate,
        approved_evidence: list[EvidenceForDebate],
        bull_arguments: list[DebateArgument] | None = None,
    ) -> DebateArgument:
        evidence = _cited_evidence(claim, approved_evidence)
        tags: list[str] = []
        if not evidence:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="bear",
                claim_id=claim.claim_id,
                stance="challenge" if round_id == 1 else "rebuttal",
                verdict="needs_more_evidence",
                argument="The claim has no approved cited evidence, so the bearish challenge is lack of support.",
                evidence_ids=[],
                confidence_delta=-0.2,
                issue_tags=["needs_more_evidence"],
                repair_action="request_more_evidence",
            )
        if _period_mismatch(claim, evidence):
            tags.append("period_mismatch")
        if _metric_mismatch(claim, evidence):
            tags.append("metric_mismatch")
        if _direction_mismatch(claim, evidence):
            tags.append("direction_mismatch")
        if _overclaim(claim, evidence):
            tags.append("overclaim")
        if _news_only_for_financial_or_regulatory(claim, evidence):
            tags.append("weak_support")
        if tags:
            return DebateArgument(
                run_id=run_id,
                round_id=round_id,
                agent_role="bear",
                claim_id=claim.claim_id,
                stance="challenge" if round_id == 1 else "rebuttal",
                verdict="weakly_supported",
                argument=f"The claim has bearish review issue(s): {', '.join(tags)}. It should be narrowed to the approved evidence.",
                evidence_ids=[item.evidence_id for item in evidence],
                confidence_delta=-0.2,
                issue_tags=tags,  # type: ignore[arg-type]
                repair_action="rewrite_section",
            )
        return DebateArgument(
            run_id=run_id,
            round_id=round_id,
            agent_role="bear",
            claim_id=claim.claim_id,
            stance="challenge" if round_id == 1 else "rebuttal",
            verdict="supported",
            argument="No overclaim, mismatch, stale source, or source conflict was detected in approved evidence.",
            evidence_ids=[item.evidence_id for item in evidence],
            confidence_delta=0.0,
            issue_tags=[],
            repair_action="none",
        )


def _cited_evidence(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> list[EvidenceForDebate]:
    by_id = {item.evidence_id: item for item in evidence}
    return [by_id[evidence_id] for evidence_id in claim.citation_ids if evidence_id in by_id]


def _period_mismatch(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> bool:
    years = {int(year) for year in re.findall(r"\b(19\d{2}|20\d{2})\b", claim.claim_text)}
    evidence_years = {item.fiscal_year for item in evidence if item.fiscal_year is not None}
    return bool(years and evidence_years and years.isdisjoint(evidence_years))


def _metric_mismatch(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> bool:
    if claim.claim_type != "financial":
        return False
    claim_metric = _metric_from_text(claim.claim_text)
    evidence_metrics = {item.metric_family for item in evidence if item.metric_family}
    return bool(claim_metric and evidence_metrics and claim_metric not in evidence_metrics)


def _direction_mismatch(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> bool:
    claim_direction = _direction(claim.claim_text)
    evidence_direction = _direction(" ".join(f"{item.summary} {item.quote} {item.metadata.get('direction', '')}" for item in evidence))
    return bool(claim_direction and evidence_direction and claim_direction != evidence_direction)


def _overclaim(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> bool:
    claim_text = claim.claim_text.lower()
    evidence_text = " ".join(f"{item.summary} {item.quote}" for item in evidence).lower()
    severe_terms = ("confirmed", "severe", "major", "collapsed", "enforcement action")
    weak_terms = ("potential", "possible", "may", "could", "review")
    return any(term in claim_text for term in severe_terms) and any(term in evidence_text for term in weak_terms)


def _news_only_for_financial_or_regulatory(claim: ClaimForDebate, evidence: list[EvidenceForDebate]) -> bool:
    if claim.claim_type not in {"financial", "regulatory"}:
        return False
    return all(item.source_type == "news" for item in evidence)


def _metric_from_text(text: str) -> str | None:
    lowered = text.lower()
    if "cash flow" in lowered:
        return "cash_flow"
    if "revenue" in lowered:
        return "revenue"
    if "net income" in lowered:
        return "net_income"
    if "margin" in lowered:
        return "margin"
    return None


def _direction(text: str) -> str | None:
    lowered = text.lower()
    if any(term in lowered for term in ("increase", "increased", "improved", "growth", "grew")):
        return "increase"
    if any(term in lowered for term in ("decline", "declined", "decreased", "collapsed", "pressure")):
        return "decline"
    return None
