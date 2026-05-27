from __future__ import annotations

import re

from dossier_agent.agents.schemas import Claim
from dossier_agent.models import EvidenceItem, RunState


def generate_initial_memo(state: RunState) -> dict:
    approved = _approved_items(state)
    if not approved:
        markdown = "Insufficient evidence: no approved evidence is available."
        return {"markdown": markdown, "claims": []}
    lines = ["# Evidence-Bound Draft", ""]
    claims: list[Claim] = []
    for index, item in enumerate(approved[:8], start=1):
        section = _claim_type(item)
        claim_id = f"claim_{index:03d}"
        lines.append(f"- {item.claim} [{item.id}]")
        claims.append(
            Claim(
                claim_id=claim_id,
                section=section,
                claim_text=item.claim,
                citation_ids=[item.id],
                claim_type=section,  # type: ignore[arg-type]
                confidence=max(0.5, min(item.confidence or 0.7, 0.95)),
            )
        )
    return {"markdown": "\n".join(lines), "claims": [claim.model_dump(mode="json") for claim in claims]}


def extract_claims_from_memo(state: RunState) -> list[Claim]:
    memo = state.memo_draft or (state.final_memo.markdown if state.final_memo else "")
    if not memo:
        generated = generate_initial_memo(state)
        return [Claim(**row) for row in generated["claims"]]
    claims: list[Claim] = []
    for index, sentence in enumerate(_claim_sentences(memo), start=1):
        citation_ids = sorted(set(re.findall(r"\[(E[0-9A-Za-z_-]+)\]", sentence)))
        cleaned = re.sub(r"\s*\[[^\]]+\]", "", sentence).strip("- ")
        claims.append(
            Claim(
                claim_id=f"claim_{index:03d}",
                section=_claim_type_from_text(cleaned),
                claim_text=cleaned,
                citation_ids=citation_ids,
                claim_type=_claim_type_from_text(cleaned),  # type: ignore[arg-type]
                confidence=0.7 if citation_ids else 0.35,
            )
        )
    return claims


def _approved_items(state: RunState) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    return [item for item in state.evidence_items if item.status == "active" and item.id in approved]


def _claim_sentences(markdown: str) -> list[str]:
    candidates = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if re.search(r"\d|risk|revenue|cash flow|margin|regulatory|news|sentiment|growth|decline|pressure", sentence, re.IGNORECASE):
                candidates.append(sentence.strip())
    return candidates


def _claim_type(item: EvidenceItem) -> str:
    return _claim_type_from_text(f"{item.claim} {item.verbatim}")


def _claim_type_from_text(text: str) -> str:
    lowered = text.lower()
    if any(term in lowered for term in ("revenue", "income", "cash flow", "eps", "margin")):
        return "financial"
    if "risk" in lowered or "item 1a" in lowered:
        return "risk_factor"
    if "news" in lowered or "headline" in lowered or "sentiment" in lowered:
        return "news"
    if "regulatory" in lowered or "lawsuit" in lowered or "investigation" in lowered or "fda" in lowered:
        return "regulatory"
    if "inflation" in lowered or "gdp" in lowered or "unemployment" in lowered or "rate" in lowered:
        return "macro"
    return "general"
