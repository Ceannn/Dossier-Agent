from __future__ import annotations

import re
from typing import Any

from dossier_agent.agents.base import BaseAgent
from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.models import EvidenceItem, RunState


class NewsAgent(BaseAgent):
    name = "news_agent"

    def handle(self, message: AgentMessage, state: RunState) -> tuple[dict[str, Any], list[str]]:
        events: list[dict[str, Any]] = []
        for item in _approved_items(state):
            source_type = str(item.metadata.get("source_type") or item.metadata.get("adapter") or "").lower()
            text = f"{item.claim} {item.verbatim}".lower()
            if "news" not in source_type and not any(term in text for term in ("headline", "recent", "sentiment", "published")):
                continue
            events.append(
                {
                    "event_type": _event_type(text),
                    "sentiment": _sentiment(text),
                    "published_at": _published_at(item),
                    "source_trust": item.metadata.get("source_trust_score", 0.7),
                    "evidence_id": item.id,
                }
            )
        return {"news_events": events}, [event["evidence_id"] for event in events]


def _approved_items(state: RunState) -> list[EvidenceItem]:
    approved = set(state.approved_evidence_ids)
    return [item for item in state.evidence_items if item.status == "active" and item.id in approved]


def _event_type(text: str) -> str:
    if "regulatory" in text or "investigation" in text:
        return "regulatory_news"
    if "demand" in text or "delivery" in text:
        return "demand_news"
    if "trial" in text or "approval" in text:
        return "product_news"
    return "market_news"


def _sentiment(text: str) -> str:
    if any(term in text for term in ("negative", "pressure", "decline", "scrutiny", "risk")):
        return "negative"
    if any(term in text for term in ("positive", "improved", "growth", "strong")):
        return "positive"
    return "neutral"


def _published_at(item: EvidenceItem) -> str:
    value = item.metadata.get("published_at")
    if value:
        return str(value)
    match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", item.verbatim)
    return match.group(1) if match else "unknown"
