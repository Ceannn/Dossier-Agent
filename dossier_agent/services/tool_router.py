from __future__ import annotations

import re
from typing import Any

from dossier_agent.models import EvidenceGap, ResearchDimension, RunState
from dossier_agent.services.research_planner import DIMENSION_TOOL_HINTS


OFFICIAL_TOOLS = {"sec_companyfacts", "sec_10k_risk", "bls", "world_bank", "openfda"}


def _metadata_context(state: RunState) -> dict[str, Any]:
    context: dict[str, Any] = {}
    for source in state.sources:
        for key in ("cik", "ticker", "company", "query", "series_id", "series_ids", "country", "indicator"):
            value = source.metadata.get(key)
            if value and key not in context:
                context[key] = value
    ticker_match = re.search(r"\b[A-Z]{1,5}\b", state.question)
    if ticker_match and "ticker" not in context:
        context["ticker"] = ticker_match.group(0)
    return context


def dimension_for_gap(state: RunState, gap: EvidenceGap) -> ResearchDimension | None:
    if gap.target_type == "subquestion":
        for subquestion in state.research_plan:
            if subquestion.id == gap.target_id:
                return subquestion.research_dimension
    text = f"{gap.title} {gap.detail} {gap.recommended_action}".lower()
    if any(term in text for term in ("financial", "revenue", "income", "cash")):
        return "financial_health"
    if any(term in text for term in ("legal", "regulatory", "privacy", "cyber")):
        return "legal_regulatory_risk"
    if any(term in text for term in ("macro", "inflation", "labor", "country")):
        return "macro_exposure"
    if any(term in text for term in ("recent", "news")):
        return "recent_news"
    if "source" in text:
        return "data_gaps"
    return None


def route_tools_for_gap(
    state: RunState,
    gap: EvidenceGap,
    *,
    official_sources_only: bool = True,
) -> list[dict[str, Any]]:
    context = _metadata_context(state)
    dimension = dimension_for_gap(state, gap)
    tool_ids = DIMENSION_TOOL_HINTS.get(dimension, []) if dimension else []
    routes: list[dict[str, Any]] = []
    for tool_id in tool_ids:
        if official_sources_only and tool_id not in OFFICIAL_TOOLS:
            continue
        config = _config_for_tool(tool_id, context)
        if config is None:
            routes.append(
                {
                    "tool_id": tool_id,
                    "config": {},
                    "skip_reason": "Missing required routing metadata.",
                    "gap_id": gap.gap_id,
                    "dimension": dimension,
                }
            )
            continue
        routes.append(
            {
                "tool_id": tool_id,
                "config": config,
                "skip_reason": "",
                "gap_id": gap.gap_id,
                "dimension": dimension,
            }
        )
    return routes


def _config_for_tool(tool_id: str, context: dict[str, Any]) -> dict[str, Any] | None:
    if tool_id in {"sec_companyfacts", "sec_10k_risk"}:
        cik = str(context.get("cik") or "").strip()
        if not cik:
            return None
        config = {"cik": cik}
        if context.get("company"):
            config["company"] = context["company"]
        if context.get("ticker"):
            config["ticker"] = context["ticker"]
        return config
    if tool_id == "google_news_rss":
        query = str(context.get("query") or context.get("company") or context.get("ticker") or "").strip()
        return {"query": query, "limit": 5} if query else None
    if tool_id == "bls":
        series_id = context.get("series_id") or context.get("series_ids")
        if not series_id:
            return None
        return {"series_id": series_id} if isinstance(series_id, str) else {"series_ids": series_id}
    if tool_id == "world_bank":
        indicator = str(context.get("indicator") or "").strip()
        if not indicator:
            return None
        return {"country": context.get("country", "US"), "indicator": indicator}
    if tool_id == "openfda":
        query = str(context.get("query") or context.get("company") or "").strip()
        if not query:
            return None
        return {"endpoint": "drug/event", "search": query, "limit": 5}
    return {}

