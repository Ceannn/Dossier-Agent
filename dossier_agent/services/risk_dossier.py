from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.services.data_sources import SEC_COMPANY_TICKERS_URL, _sec_headers, default_data_source_registry


@dataclass(frozen=True)
class CompanyIdentity:
    company_name: str
    ticker: str | None
    cik: str | None
    match_source: str


@dataclass(frozen=True)
class SourceBuildError:
    adapter: str
    detail: str
    required: bool = False


def _normalize_company_name(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return re.sub(r"\b(?:inc|corp|corporation|company|co|plc|ltd|limited|class|common|stock)\b", "", normalized).strip()


def resolve_sec_company_identity(
    *,
    ticker: str | None = None,
    company: str | None = None,
    cik: str | None = None,
) -> CompanyIdentity:
    cleaned_cik = (cik or "").strip()
    cleaned_ticker = (ticker or "").strip().upper() or None
    cleaned_company = (company or "").strip() or None
    if cleaned_cik:
        return CompanyIdentity(
            company_name=cleaned_company or cleaned_ticker or f"CIK {cleaned_cik.zfill(10)}",
            ticker=cleaned_ticker,
            cik=cleaned_cik.zfill(10),
            match_source="request_cik",
        )

    if not cleaned_ticker and not cleaned_company:
        raise ValueError("ticker, company, or cik is required.")

    response = httpx.get(SEC_COMPANY_TICKERS_URL, headers=_sec_headers(), timeout=30.0)
    response.raise_for_status()
    rows = list(response.json().values())

    if cleaned_ticker:
        for row in rows:
            if str(row.get("ticker", "")).upper() == cleaned_ticker:
                return CompanyIdentity(
                    company_name=str(row.get("title") or cleaned_company or cleaned_ticker),
                    ticker=cleaned_ticker,
                    cik=str(row["cik_str"]).zfill(10),
                    match_source="sec_company_tickers_exact_ticker",
                )

    if cleaned_company:
        target = _normalize_company_name(cleaned_company)
        exact_matches = [
            row for row in rows if _normalize_company_name(str(row.get("title") or "")) == target
        ]
        substring_matches = [
            row
            for row in rows
            if target and target in _normalize_company_name(str(row.get("title") or ""))
        ]
        for row in exact_matches or substring_matches:
            return CompanyIdentity(
                company_name=str(row.get("title") or cleaned_company),
                ticker=str(row.get("ticker") or "").upper() or cleaned_ticker,
                cik=str(row["cik_str"]).zfill(10),
                match_source="sec_company_tickers_company_name",
            )

    raise ValueError(f"Could not resolve SEC company identity for {cleaned_ticker or cleaned_company}.")


def build_company_risk_question(identity: CompanyIdentity) -> str:
    label = identity.company_name
    if identity.ticker:
        label = f"{identity.company_name} ({identity.ticker})"
    return (
        f"Build a risk dossier for {label}: summarize reported performance, material risk factors, "
        "recent news signals, conflicting interpretations, citation-backed evidence, and low-confidence areas."
    )


def build_company_risk_sources(
    identity: CompanyIdentity,
    *,
    news_limit: int = 8,
    risk_limit: int = 8,
) -> tuple[list[SourceInput], list[SourceBuildError]]:
    registry = default_data_source_registry()
    sources: list[SourceInput] = []
    errors: list[SourceBuildError] = []

    def add(adapter: str, config: dict[str, Any], *, required: bool = False) -> None:
        try:
            sources.extend(registry.preview({"adapter": adapter, **config}))
        except Exception as exc:
            errors.append(SourceBuildError(adapter=adapter, detail=str(exc), required=required))

    if identity.cik:
        add("sec_companyfacts", {"cik": identity.cik}, required=True)
        add(
            "sec_10k_risk",
            {
                "cik": identity.cik,
                "company": identity.company_name,
                "ticker": identity.ticker or "",
                "limit": risk_limit,
            },
            required=False,
        )
    else:
        errors.append(SourceBuildError(adapter="sec_companyfacts", detail="CIK is unavailable.", required=True))

    news_query = f"{identity.company_name} {identity.ticker or ''} risk earnings".strip()
    add("google_news_rss", {"query": news_query, "limit": news_limit}, required=False)
    return sources, errors


def auto_keep_both_conflict_actions(conflict_ids: list[str]) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict_id,
            detail={
                "resolution": "keep_both",
                "user_rationale": (
                    "Flagship risk dossier keeps both sides so conflicting interpretations remain visible "
                    "for human review."
                ),
            },
        )
        for conflict_id in conflict_ids
    ]
