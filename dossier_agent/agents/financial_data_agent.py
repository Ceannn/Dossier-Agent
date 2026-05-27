from __future__ import annotations

import re
from typing import Any

from dossier_agent.agents.base import BaseAgent
from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.models import EvidenceItem, RunState


class FinancialDataAgent(BaseAgent):
    name = "financial_data_agent"

    def handle(self, message: AgentMessage, state: RunState) -> tuple[dict[str, Any], list[str]]:
        items = _approved_items(state)
        facts: list[dict[str, Any]] = []
        for item in items:
            text = f"{item.claim} {item.verbatim}"
            metric = _metric(text)
            if not metric:
                continue
            facts.append(
                {
                    "metric": metric,
                    "period": _period(text),
                    "basis": _basis(text),
                    "direction": _direction(text),
                    "evidence_id": item.id,
                }
            )
        return {"financial_facts": facts}, [fact["evidence_id"] for fact in facts]


def _approved_items(state: RunState) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    return [item for item in state.evidence_items if item.status == "active" and item.id in approved]


def _metric(text: str) -> str | None:
    lowered = text.lower()
    if "cash flow" in lowered:
        return "cash_flow"
    if "net income" in lowered or "net loss" in lowered:
        return "net_income"
    if "eps" in lowered or "earnings per share" in lowered:
        return "eps"
    if "margin" in lowered:
        return "margin"
    if "revenue" in lowered or "sales" in lowered:
        return "revenue"
    return None


def _period(text: str) -> str:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
    return match.group(1) if match else "unknown"


def _basis(text: str) -> str:
    lowered = text.lower()
    if "non-gaap" in lowered or "non gaap" in lowered:
        return "non-GAAP"
    if "gaap" in lowered or "official sec" in lowered:
        return "GAAP"
    return "unknown"


def _direction(text: str) -> str:
    lowered = text.lower()
    if any(term in lowered for term in ("decline", "decreased", "fell", "pressure", "loss")):
        return "decline"
    if any(term in lowered for term in ("increase", "grew", "growth", "improved", "strong")):
        return "increase"
    return "unknown"
