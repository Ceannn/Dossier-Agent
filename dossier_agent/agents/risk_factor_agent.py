from __future__ import annotations

from typing import Any

from dossier_agent.agents.base import BaseAgent
from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.models import EvidenceItem, RunState


class RiskFactorAgent(BaseAgent):
    name = "risk_factor_agent"

    def handle(self, message: AgentMessage, state: RunState) -> tuple[dict[str, Any], list[str]]:
        risk_factors: list[dict[str, Any]] = []
        for item in _approved_items(state):
            text = f"{item.claim} {item.verbatim}".lower()
            if not any(term in text for term in ("risk", "regulatory", "supply", "competition", "lawsuit", "investigation", "legal")):
                continue
            risk_factors.append(
                {
                    "risk_type": _risk_type(text),
                    "summary": item.claim,
                    "evidence_id": item.id,
                }
            )
        return {"risk_factors": risk_factors}, [item["evidence_id"] for item in risk_factors]


def _approved_items(state: RunState) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    return [item for item in state.evidence_items if item.status == "active" and item.id in approved]


def _risk_type(text: str) -> str:
    if "regulatory" in text or "fda" in text or "investigation" in text:
        return "regulatory"
    if "supply" in text or "manufactur" in text:
        return "supply_chain"
    if "competition" in text or "competitive" in text:
        return "competition"
    if "lawsuit" in text or "legal" in text:
        return "legal"
    return "business_risk"
