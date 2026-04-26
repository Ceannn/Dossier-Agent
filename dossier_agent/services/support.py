from __future__ import annotations

from dossier_agent.models import ClaimSupportMatrix, ClaimSupportRow, EvidenceItem
from dossier_agent.services.eval import extract_claim_citation_pairs


def _label_for(score: float) -> str:
    if score >= 0.78:
        return "strong"
    if score >= 0.52:
        return "partial"
    if score >= 0.25:
        return "weak"
    return "unsupported"


def _score_claim(claim: str, evidence: list[EvidenceItem]) -> tuple[float, list[str]]:
    factors: list[str] = []
    if not evidence:
        return 0.0, ["No cited evidence was found for this claim."]

    evidence_count = len(evidence)
    source_count = len({item.source.uri for item in evidence})
    score = 0.35

    if evidence_count >= 2:
        score += 0.18
    else:
        factors.append("Only one evidence item supports this claim.")

    if source_count >= 2:
        score += 0.22
    else:
        factors.append("Support comes from a single source.")

    claim_lower = claim.lower()
    direct_overlap = 0
    for item in evidence:
        item_text = f"{item.claim} {item.verbatim}".lower()
        if item.claim.lower() in claim_lower or claim_lower[:80] in item_text:
            direct_overlap += 1
    if direct_overlap:
        score += min(0.25, direct_overlap * 0.13)
    else:
        factors.append("Claim wording is not a direct restatement of cited evidence.")

    if any(item.conflicts_with for item in evidence):
        score -= 0.12
        factors.append("At least one cited evidence item was involved in a detected conflict.")

    if any(term in claim_lower for term in ("may", "could", "future", "guidance", "expect", "likely")):
        score -= 0.08
        factors.append("Claim contains forward-looking or uncertain language.")

    return round(max(min(score, 1.0), 0.0), 2), factors


def build_claim_support_matrix(
    run_id: str,
    markdown: str,
    evidence_items: list[EvidenceItem],
) -> ClaimSupportMatrix:
    item_map = {item.id: item for item in evidence_items}
    grouped: dict[str, list[str]] = {}
    for claim, citation_id in extract_claim_citation_pairs(markdown):
        grouped.setdefault(claim, [])
        if citation_id not in grouped[claim]:
            grouped[claim].append(citation_id)

    rows: list[ClaimSupportRow] = []
    for claim, citation_ids in grouped.items():
        cited = [item_map[citation_id] for citation_id in citation_ids if citation_id in item_map]
        score, factors = _score_claim(claim, cited)
        rows.append(
            ClaimSupportRow(
                claim=claim,
                citation_ids=citation_ids,
                evidence_ids=[item.id for item in cited],
                source_uris=sorted({item.source.uri for item in cited}),
                support_label=_label_for(score),  # type: ignore[arg-type]
                support_score=score,
                evidence_count=len(cited),
                source_count=len({item.source.uri for item in cited}),
                uncertainty_factors=factors,
            )
        )

    counts = {
        "strong": len([row for row in rows if row.support_label == "strong"]),
        "partial": len([row for row in rows if row.support_label == "partial"]),
        "weak": len([row for row in rows if row.support_label == "weak"]),
        "unsupported": len([row for row in rows if row.support_label == "unsupported"]),
    }
    avg_score = round(sum(row.support_score for row in rows) / len(rows), 2) if rows else 0.0
    return ClaimSupportMatrix(
        run_id=run_id,
        total_claims=len(rows),
        strong_count=counts["strong"],
        partial_count=counts["partial"],
        weak_count=counts["weak"],
        unsupported_count=counts["unsupported"],
        avg_support_score=avg_score,
        rows=rows,
    )
