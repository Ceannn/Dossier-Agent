from __future__ import annotations

import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from dossier_agent.models import EvidenceItem, SourceAssessment, SourceRef, TemporalFlag


OFFICIAL_HINTS = {
    "annual report",
    "earnings",
    "investor",
    "shareholder",
    "management",
    "issuer",
    "official",
    "form 10",
    "10-k",
    "10-q",
    "results",
}
ANALYST_HINTS = {"analyst", "research", "broker", "sell-side", "investment bank", "coverage"}
COMMENTARY_HINTS = {"commentary", "blog", "newsletter", "opinion", "market note", "forum"}
FUTURE_MARKERS = {"may", "could", "might", "future", "next year", "later", "guidance", "outlook"}


def _normalized_source_text(source: SourceRef) -> str:
    parts = [source.uri, source.title or "", source.location or ""]
    parsed = urlparse(source.uri)
    if parsed.netloc:
        parts.append(parsed.netloc)
    return " ".join(part.lower() for part in parts if part)


def infer_source_kind(source: SourceRef) -> str:
    haystack = _normalized_source_text(source)
    if source.type == "text":
        if any(hint in haystack for hint in OFFICIAL_HINTS):
            return "management_statement"
        if any(hint in haystack for hint in ANALYST_HINTS):
            return "analyst_note"
        if any(hint in haystack for hint in COMMENTARY_HINTS):
            return "market_commentary"
        return "user_pasted"
    if source.type == "pdf":
        if any(hint in haystack for hint in OFFICIAL_HINTS):
            return "official_filing"
        if any(hint in haystack for hint in ANALYST_HINTS):
            return "analyst_report"
        return "document_pdf"
    if any(hint in haystack for hint in OFFICIAL_HINTS):
        return "official_page"
    if any(hint in haystack for hint in ANALYST_HINTS):
        return "analyst_page"
    if any(hint in haystack for hint in COMMENTARY_HINTS):
        return "market_commentary"
    return "web_page"


def assess_source_reliability(
    source: SourceRef,
    cited_evidence_ids: list[str] | None = None,
) -> SourceAssessment:
    source_kind = infer_source_kind(source)
    if source_kind in {"management_statement", "official_filing", "official_page"}:
        label = "primary"
        reason = "Source appears to be issuer- or company-originated material."
    elif source_kind in {"analyst_report", "analyst_page", "analyst_note"}:
        label = "secondary"
        reason = "Source appears to be third-party analyst or research material."
    elif source_kind == "market_commentary":
        label = "commentary"
        reason = "Source appears to be commentary or opinion-style material."
    else:
        label = "unknown"
        reason = "Source provenance is not strong enough to classify confidently."
    return SourceAssessment(
        source_uri=source.uri,
        source_title=source.title,
        source_kind=source_kind,
        reliability_label=label,
        reason=reason,
        cited_evidence_ids=cited_evidence_ids or [],
    )


def extract_years(text: str) -> list[str]:
    return sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", text)))


def is_future_looking_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in FUTURE_MARKERS)


def build_temporal_flag(item: EvidenceItem, now: datetime | None = None) -> TemporalFlag:
    current = now or datetime.now(timezone.utc)
    years = extract_years(item.claim)
    latest_year = max((int(year) for year in years), default=None)
    future_looking = is_future_looking_text(item.claim)
    stale_risk = latest_year is not None and not future_looking and latest_year <= current.year - 2

    if future_looking and years:
        time_reference = ", ".join(years) + " + future-looking language"
        reason = "Claim mixes explicit year references with forward-looking language."
    elif future_looking:
        time_reference = "future-looking language"
        reason = "Claim contains forward-looking language."
    elif years:
        time_reference = ", ".join(years)
        if stale_risk:
            reason = "Claim appears historical and may be stale for a current recommendation."
        else:
            reason = "Claim references explicit historical periods."
    else:
        time_reference = "no explicit time reference"
        reason = "Claim has no explicit time reference."

    return TemporalFlag(
        evidence_id=item.id,
        claim=item.claim,
        source_uri=item.source.uri,
        time_reference=time_reference,
        is_future_looking=future_looking,
        is_stale_risk=stale_risk,
        reason=reason,
    )
