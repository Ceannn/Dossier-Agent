from __future__ import annotations

from dossier_agent.models import ResearchDimension, SubQuestion


DIMENSION_TOOL_HINTS: dict[ResearchDimension, list[str]] = {
    "business_risk": ["sec_10k_risk"],
    "financial_health": ["sec_companyfacts"],
    "legal_regulatory_risk": ["sec_10k_risk", "openfda"],
    "macro_exposure": ["bls", "world_bank"],
    "recent_news": ["google_news_rss"],
    "data_gaps": ["sec_companyfacts", "sec_10k_risk", "google_news_rss"],
}

DIMENSION_QUESTIONS: list[tuple[ResearchDimension, str, str, list[str]]] = [
    (
        "business_risk",
        "What are the company's core business model risks and competitive pressure points?",
        "Separate durable operating risks from generic boilerplate.",
        ["10-K", "official filing"],
    ),
    (
        "financial_health",
        "What do the latest official annual financial facts say about revenue, profitability, and cash generation?",
        "Anchor the dossier in official financial metrics before interpreting risk.",
        ["SEC companyfacts", "official financial data"],
    ),
    (
        "legal_regulatory_risk",
        "What material legal, regulatory, cybersecurity, privacy, or compliance risks are disclosed?",
        "Capture regulated-risk exposure without mixing it with general business risk.",
        ["10-K", "official regulatory data"],
    ),
    (
        "macro_exposure",
        "What macro, labor, rate, inflation, or country exposure could change the risk profile?",
        "Use official macro indicators when the company context suggests macro sensitivity.",
        ["BLS", "World Bank"],
    ),
    (
        "recent_news",
        "What recent external developments could update or contradict the official filing picture?",
        "Treat news as update evidence, not as a substitute for official filings.",
        ["news RSS", "recent news"],
    ),
    (
        "data_gaps",
        "Where is the evidence base thin, conflicting, stale, or missing a primary source?",
        "Make uncertainty explicit and trigger targeted repair instead of silent hand-waving.",
        ["evidence gap report", "repair tools"],
    ),
]


def build_flagship_research_plan(question: str, existing_plan: list[SubQuestion] | None = None) -> list[SubQuestion]:
    by_dimension = {
        item.research_dimension: item
        for item in existing_plan or []
        if item.research_dimension is not None
    }
    output: list[SubQuestion] = []
    for index, (dimension, prompt, rationale, target_sources) in enumerate(DIMENSION_QUESTIONS, start=1):
        existing = by_dimension.get(dimension)
        if existing is not None:
            output.append(
                existing.model_copy(
                    update={
                        "tool_hints": existing.tool_hints or DIMENSION_TOOL_HINTS[dimension],
                        "target_sources": existing.target_sources or target_sources,
                    }
                )
            )
            continue
        output.append(
            SubQuestion(
                id=f"SQ_{index}_{dimension.upper()}",
                question=f"{prompt} Main task: {question}",
                rationale=rationale,
                target_sources=target_sources,
                research_dimension=dimension,
                tool_hints=DIMENSION_TOOL_HINTS[dimension],
            )
        )
    return output

