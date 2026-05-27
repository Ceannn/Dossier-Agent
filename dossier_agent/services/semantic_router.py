from __future__ import annotations

import re

from dossier_agent.models import RouterOutput


INTENT_RULES: dict[str, dict[str, object]] = {
    "financial_facts": {
        "signals": ("revenue", "net income", "margin", "cash flow", "eps"),
        "tools": ("sec_companyfacts",),
    },
    "risk_factors": {
        "signals": ("risk", "item 1a", "10-k", "risk factor"),
        "tools": ("sec_10k_risk",),
    },
    "news_sentiment": {
        "signals": ("news", "recent", "headline", "sentiment"),
        "tools": ("google_news_rss",),
    },
    "regulatory_or_litigation": {
        "signals": ("lawsuit", "investigation", "regulatory", "fda"),
        "tools": ("openfda", "google_news_rss"),
    },
    "macro_data": {
        "signals": ("inflation", "unemployment", "gdp", "macro", "rate"),
        "tools": ("bls", "world_bank"),
    },
    "company_overview": {
        "signals": ("overview", "business", "company", "profile"),
        "tools": ("sec_companyfacts", "google_news_rss"),
    },
}


def _signal_pattern(signal: str) -> re.Pattern[str]:
    escaped = re.escape(signal).replace(r"\ ", r"[\s\-]+")
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


def route_query(query: str) -> RouterOutput:
    query = query.strip()
    matched_by_intent: dict[str, list[str]] = {}
    for intent, rule in INTENT_RULES.items():
        signals = [str(signal) for signal in rule["signals"]]  # type: ignore[index]
        matched = [signal for signal in signals if _signal_pattern(signal).search(query)]
        if matched:
            matched_by_intent[intent] = matched

    if len(matched_by_intent) > 1:
        intent = "mixed_due_diligence"
        matched_signals = [signal for values in matched_by_intent.values() for signal in values]
        tool_ids: list[str] = []
        for matched_intent in matched_by_intent:
            for tool_id in INTENT_RULES[matched_intent]["tools"]:  # type: ignore[index]
                if str(tool_id) not in tool_ids:
                    tool_ids.append(str(tool_id))
        confidence = min(0.95, 0.58 + 0.08 * len(matched_signals) + 0.04 * len(tool_ids))
        return RouterOutput(
            intent=intent,
            confidence=round(confidence, 2),
            matched_signals=matched_signals,
            suggested_tools=tool_ids,
        )

    if matched_by_intent:
        matched_intent = next(iter(matched_by_intent))
        matched_signals = matched_by_intent[matched_intent]
        tools = [str(tool_id) for tool_id in INTENT_RULES[matched_intent]["tools"]]  # type: ignore[index]
        confidence = min(0.92, 0.62 + 0.1 * len(matched_signals))
        return RouterOutput(
            intent=matched_intent,  # type: ignore[arg-type]
            confidence=round(confidence, 2),
            matched_signals=matched_signals,
            suggested_tools=tools,
        )

    return RouterOutput(
        intent="company_overview",
        confidence=0.42,
        matched_signals=[],
        suggested_tools=["sec_companyfacts", "google_news_rss"],
    )


class SemanticRouter:
    def route(self, query: str) -> RouterOutput:
        return route_query(query)
