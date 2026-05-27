from __future__ import annotations

import html
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import quote_plus

import httpx

from dossier_agent.models import ResearchToolSpec, SourceInput


SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dashes}/{document}"
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
DEFAULT_SEC_USER_AGENT = "Dossier-Agent data-source contact@example.com"


class DataSourceAdapter(Protocol):
    adapter_id: str

    def preview(self, config: dict[str, Any]) -> list[SourceInput]: ...


@dataclass
class DataSourceRegistry:
    adapters: dict[str, DataSourceAdapter]

    def get(self, adapter_id: str) -> DataSourceAdapter:
        try:
            return self.adapters[adapter_id]
        except KeyError as exc:
            raise ValueError(f"Unknown data source adapter: {adapter_id}") from exc

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        adapter_id = str(config.get("adapter") or config.get("adapter_id") or "").strip()
        if not adapter_id:
            raise ValueError("Adapter id is required.")
        return self.get(adapter_id).preview(config)

    def tool_specs(self) -> list[ResearchToolSpec]:
        return [_tool_spec_for(adapter_id) for adapter_id in sorted(self.adapters)]

    def preview_tool(self, tool_id: str, config: dict[str, Any]) -> list[SourceInput]:
        merged = dict(config)
        merged["adapter"] = tool_id
        return self.preview(merged)


def _tool_spec_for(adapter_id: str) -> ResearchToolSpec:
    specs: dict[str, ResearchToolSpec] = {
        "sec_companyfacts": ResearchToolSpec(
            tool_id="sec_companyfacts",
            label="SEC Companyfacts",
            description="Official SEC XBRL company facts for annual financial metrics.",
            official_source=True,
            input_schema={"cik": "SEC CIK, zero padded or raw integer", "ciks": "Optional list of CIKs"},
            default_for_dimensions=["financial_health", "data_gaps"],
        ),
        "sec_10k_risk": ResearchToolSpec(
            tool_id="sec_10k_risk",
            label="SEC 10-K Item 1A",
            description="Official latest 10-K risk factor extraction.",
            official_source=True,
            input_schema={"cik": "SEC CIK", "company": "Company name", "ticker": "Ticker", "limit": "Paragraph limit"},
            default_for_dimensions=["business_risk", "legal_regulatory_risk", "data_gaps"],
        ),
        "google_news_rss": ResearchToolSpec(
            tool_id="google_news_rss",
            label="Google News RSS",
            description="Recent news headlines and summaries for update evidence.",
            input_schema={"query": "News search query", "limit": "Item limit"},
            default_for_dimensions=["recent_news", "data_gaps"],
        ),
        "bls": ResearchToolSpec(
            tool_id="bls",
            label="BLS Public API",
            description="Official US labor and price time-series data.",
            official_source=True,
            input_schema={"series_id": "BLS series id", "series_ids": "Optional list", "start_year": "YYYY", "end_year": "YYYY"},
            default_for_dimensions=["macro_exposure"],
        ),
        "world_bank": ResearchToolSpec(
            tool_id="world_bank",
            label="World Bank Indicators",
            description="Official country-level macro indicators.",
            official_source=True,
            input_schema={"country": "Country code", "indicator": "World Bank indicator id"},
            default_for_dimensions=["macro_exposure"],
        ),
        "openfda": ResearchToolSpec(
            tool_id="openfda",
            label="openFDA",
            description="Official FDA adverse-event, enforcement, and product data.",
            official_source=True,
            input_schema={"endpoint": "FDA endpoint", "search": "Search expression", "limit": "Item limit"},
            default_for_dimensions=["legal_regulatory_risk"],
        ),
        "fred": ResearchToolSpec(
            tool_id="fred",
            label="FRED",
            description="Optional-key macro adapter skeleton.",
            requires_api_key=True,
            input_schema={"api_key": "Optional API key"},
            default_for_dimensions=["macro_exposure"],
        ),
        "eia": ResearchToolSpec(
            tool_id="eia",
            label="EIA",
            description="Optional-key energy data adapter skeleton.",
            requires_api_key=True,
            input_schema={"api_key": "Optional API key"},
            default_for_dimensions=["macro_exposure"],
        ),
    }
    return specs.get(
        adapter_id,
        ResearchToolSpec(
            tool_id=adapter_id,
            label=adapter_id,
            description="Registered research tool.",
            input_schema={},
            default_for_dimensions=[],
        ),
    )


def _sec_headers() -> dict[str, str]:
    return {"User-Agent": os.getenv("SEC_USER_AGENT", DEFAULT_SEC_USER_AGENT)}


def _duration_days(fact: dict[str, Any]) -> int:
    try:
        return (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    except Exception:
        return 0


def _annual_usd_facts(companyfacts: dict[str, Any], tag: str) -> list[dict[str, Any]]:
    facts = companyfacts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
    annual = [
        fact
        for fact in facts
        if fact.get("form") in {"10-K", "10-K/A"}
        and fact.get("fp") == "FY"
        and fact.get("start")
        and fact.get("end")
        and 330 <= _duration_days(fact) <= 380
    ]
    annual.sort(key=lambda fact: (fact.get("end", ""), fact.get("filed", "")), reverse=True)
    by_end: dict[str, dict[str, Any]] = {}
    for fact in annual:
        end = fact["end"]
        if end not in by_end or fact.get("filed", "") > by_end[end].get("filed", ""):
            by_end[end] = fact
    return sorted(by_end.values(), key=lambda fact: fact["end"], reverse=True)


def _latest_annual_usd_fact_pair(companyfacts: dict[str, Any], tags: list[str]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for tag in tags:
        facts = _annual_usd_facts(companyfacts, tag)
        if len(facts) >= 2:
            candidates.append((tag, facts[0], facts[1]))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[1].get("end", ""), item[1].get("filed", "")))


def _format_usd(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.3f} billion"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.3f} million"
    return f"${value:,.0f}"


class SecCompanyFactsAdapter:
    adapter_id = "sec_companyfacts"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        ciks = config.get("ciks") or ([config["cik"]] if config.get("cik") else [])
        if not ciks:
            raise ValueError("sec_companyfacts requires cik or ciks.")
        return [self._source_for_cik(str(cik).zfill(10)) for cik in ciks]

    def _source_for_cik(self, cik: str) -> SourceInput:
        response = httpx.get(SEC_COMPANYFACTS_URL.format(cik=cik), headers=_sec_headers(), timeout=30.0)
        response.raise_for_status()
        companyfacts = response.json()
        entity_name = companyfacts.get("entityName", f"CIK {cik}")
        metric_tags = {
            "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
            "net income": ["NetIncomeLoss"],
            "operating income": ["OperatingIncomeLoss"],
        }
        lines = [
            f"Official SEC companyfacts source for {entity_name} (CIK {cik}).",
            f"Source URL: {SEC_COMPANYFACTS_URL.format(cik=cik)}.",
        ]
        for metric, tags in metric_tags.items():
            fact_pair = _latest_annual_usd_fact_pair(companyfacts, tags)
            if fact_pair is None:
                continue
            tag_used, latest, prior = fact_pair
            prior_value = float(prior["val"])
            latest_value = float(latest["val"])
            change = ((latest_value - prior_value) / abs(prior_value) * 100) if prior_value else 0.0
            direction = "grew" if change > 0 else "decreased" if change < 0 else "was flat"
            lines.append(
                f"{entity_name} {metric} for the annual period ended {latest['end']} was "
                f"{_format_usd(latest_value)}, compared with {_format_usd(prior_value)} for {prior['end']}; "
                f"{metric} {direction} {abs(change):.1f}% versus the prior annual period. "
                f"SEC XBRL tag: {tag_used}; filing date: {latest.get('filed', '')}."
            )
        return SourceInput(
            type="text",
            label=f"SEC companyfacts - {entity_name}",
            content="\n\n".join(lines),
            metadata={"adapter": self.adapter_id, "cik": cik, "official_source": True},
        )


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "nav", "footer", "header"}:
            self.skip_depth += 1
        if tag in {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "footer", "header"} and self.skip_depth > 0:
            self.skip_depth -= 1
        if tag in {"p", "div", "tr", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"\n\s*\n+", "\n\n", html.unescape("".join(self.parts))).strip()


def _strip_html(raw: str) -> str:
    parser = _HTMLTextParser()
    parser.feed(raw)
    return parser.text()


class SecRiskFactorsAdapter:
    adapter_id = "sec_10k_risk"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        cik = str(config.get("cik") or "").zfill(10)
        company = str(config.get("company") or f"CIK {cik}")
        ticker = str(config.get("ticker") or "")
        if not cik.strip("0"):
            raise ValueError("sec_10k_risk requires cik.")
        metadata = self._latest_10k_metadata(cik)
        filing = httpx.get(metadata["url"], headers=_sec_headers(), timeout=30.0)
        filing.raise_for_status()
        risk_text = self._extract_item_1a_text(filing.text)
        paragraphs = self._select_risk_paragraphs(risk_text, int(config.get("limit", 8)))
        lines = [
            f"Official SEC 10-K Item 1A Risk Factors excerpt for {company}{f' ({ticker})' if ticker else ''}.",
            f"Filing date: {metadata['filing_date']}. Filing URL: {metadata['url']}.",
        ] + [f"Risk factor excerpt {idx}: {paragraph}" for idx, paragraph in enumerate(paragraphs, start=1)]
        return [
            SourceInput(
                type="text",
                label=f"Latest 10-K risk factors - {company}",
                content="\n\n".join(lines),
                metadata={"adapter": self.adapter_id, "cik": cik, "filing_url": metadata["url"], "official_source": True},
            )
        ]

    def _latest_10k_metadata(self, cik: str) -> dict[str, str]:
        response = httpx.get(SEC_SUBMISSIONS_URL.format(cik=cik), headers=_sec_headers(), timeout=30.0)
        response.raise_for_status()
        recent = response.json()["filings"]["recent"]
        for index, form in enumerate(recent["form"]):
            if form == "10-K":
                accession = recent["accessionNumber"][index]
                document = recent["primaryDocument"][index]
                return {
                    "filing_date": recent["filingDate"][index],
                    "url": SEC_ARCHIVES_URL.format(
                        cik_int=int(cik),
                        accession_no_dashes=accession.replace("-", ""),
                        document=document,
                    ),
                }
        raise RuntimeError(f"No recent 10-K found for CIK {cik}.")

    def _extract_item_1a_text(self, filing_html: str) -> str:
        normalized = re.sub(r"\s+", " ", _strip_html(filing_html))
        lower = normalized.lower()
        start_matches = list(re.finditer(r"\bitem\s+1a\.?\s+risk factors\b", lower))
        if not start_matches:
            start_matches = list(re.finditer(r"\brisk factors\b", lower))
        if not start_matches:
            raise RuntimeError("Could not locate Item 1A Risk Factors in filing.")
        candidates: list[str] = []
        for start_match in start_matches:
            tail = lower[start_match.end() :]
            end_match = re.search(
                r"\bitem\s+1b\.?\s+unresolved staff comments\b|\bitem\s+2\.?\s+properties\b",
                tail,
            )
            end = start_match.end() + end_match.start() if end_match else min(len(normalized), start_match.start() + 80000)
            candidate = normalized[start_match.start() : end].strip()
            if len(candidate) >= 80:
                candidates.append(candidate)
        if not candidates:
            raise RuntimeError("Could not extract readable Item 1A Risk Factors text.")
        return max(candidates, key=len)

    def _select_risk_paragraphs(self, item_1a_text: str, limit: int) -> list[str]:
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", item_1a_text) if len(sentence.strip()) >= 80]
        keywords = ("competition", "supply", "demand", "regulatory", "cyber", "privacy", "geopolitical", "customer", "risk")
        selected = [sentence for sentence in sentences if any(keyword in sentence.lower() for keyword in keywords)]
        return (selected or sentences)[:limit]


class GoogleNewsRSSAdapter:
    adapter_id = "google_news_rss"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        query = str(config.get("query") or config.get("news_query") or "").strip()
        if not query:
            raise ValueError("google_news_rss requires query.")
        limit = int(config.get("limit", 8))
        url = GOOGLE_NEWS_RSS_URL.format(query=quote_plus(query))
        response = httpx.get(url, follow_redirects=True, timeout=30.0)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        items = root.findall("./channel/item")[:limit]
        if not items:
            raise RuntimeError(f"No Google News RSS items found for query: {query}")
        lines = [f"Recent Google News RSS headlines for query: {query}.", f"RSS URL: {url}."]
        for index, item in enumerate(items, start=1):
            title = re.sub(r"\s+", " ", _strip_html(item.findtext("title") or "")).strip()
            source = re.sub(r"\s+", " ", _strip_html(item.findtext("source") or "Unknown source")).strip()
            pub_date = re.sub(r"\s+", " ", item.findtext("pubDate") or "").strip()
            description = re.sub(r"\s+", " ", _strip_html(item.findtext("description") or "")).strip()
            link = re.sub(r"\s+", " ", item.findtext("link") or "").strip()
            lines.append(f"News item {index}: {title}. Publisher: {source}. Published: {pub_date}. Summary: {description}. Link: {link}")
        return [SourceInput(type="text", label=f"Recent news RSS - {query}", content="\n\n".join(lines), metadata={"adapter": self.adapter_id, "query": query})]


class BLSAdapter:
    adapter_id = "bls"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        series_ids = config.get("series_ids") or ([config["series_id"]] if config.get("series_id") else [])
        if not series_ids:
            raise ValueError("bls requires series_id or series_ids.")
        start_year = str(config.get("start_year", "2023"))
        end_year = str(config.get("end_year", "2026"))
        response = httpx.post(
            "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            json={"seriesid": series_ids, "startyear": start_year, "endyear": end_year},
            timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
        lines = [f"Official BLS time series data for {', '.join(series_ids)} ({start_year}-{end_year})."]
        for series in payload.get("Results", {}).get("series", []):
            for item in series.get("data", [])[: int(config.get("limit", 12))]:
                lines.append(f"{series['seriesID']} {item.get('periodName')} {item.get('year')}: {item.get('value')}")
        return [SourceInput(type="text", label="BLS official time series", content="\n".join(lines), metadata={"adapter": self.adapter_id, "official_source": True})]


class WorldBankAdapter:
    adapter_id = "world_bank"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        country = str(config.get("country", "US"))
        indicator = str(config.get("indicator") or "")
        if not indicator:
            raise ValueError("world_bank requires indicator.")
        url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}?format=json&per_page={int(config.get('limit', 10))}"
        response = httpx.get(url, timeout=30.0)
        response.raise_for_status()
        payload = response.json()
        rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
        lines = [f"Official World Bank indicator {indicator} for {country}. Source URL: {url}."]
        for row in rows:
            lines.append(f"{row.get('country', {}).get('value', country)} {row.get('date')}: {row.get('value')}")
        return [SourceInput(type="text", label=f"World Bank {indicator} - {country}", content="\n".join(lines), metadata={"adapter": self.adapter_id, "official_source": True})]


class OpenFDAAdapter:
    adapter_id = "openfda"

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        endpoint = str(config.get("endpoint", "drug/event")).strip("/")
        search = str(config.get("search") or "")
        limit = int(config.get("limit", 10))
        url = f"https://api.fda.gov/{endpoint}.json?limit={limit}"
        if search:
            url += f"&search={quote_plus(search)}"
        response = httpx.get(url, timeout=30.0)
        response.raise_for_status()
        results = response.json().get("results", [])
        lines = [f"Official openFDA data from endpoint {endpoint}. Source URL: {url}."]
        for index, item in enumerate(results, start=1):
            lines.append(f"Record {index}: {str(item)[:800]}")
        return [SourceInput(type="text", label=f"openFDA {endpoint}", content="\n\n".join(lines), metadata={"adapter": self.adapter_id, "official_source": True})]


class OptionalKeyAdapter:
    def __init__(self, adapter_id: str, env_var: str) -> None:
        self.adapter_id = adapter_id
        self.env_var = env_var

    def preview(self, config: dict[str, Any]) -> list[SourceInput]:
        if not (config.get("api_key") or os.getenv(self.env_var)):
            raise ValueError(f"{self.adapter_id} requires api_key or {self.env_var}.")
        return [
            SourceInput(
                type="text",
                label=f"{self.adapter_id} adapter skeleton",
                content=f"{self.adapter_id} is configured with an API key, but endpoint-specific extraction is not implemented yet.",
                metadata={"adapter": self.adapter_id, "requires_api_key": True},
            )
        ]


def default_data_source_registry() -> DataSourceRegistry:
    adapters: list[DataSourceAdapter] = [
        SecCompanyFactsAdapter(),
        SecRiskFactorsAdapter(),
        GoogleNewsRSSAdapter(),
        BLSAdapter(),
        WorldBankAdapter(),
        OpenFDAAdapter(),
        OptionalKeyAdapter("fred", "FRED_API_KEY"),
        OptionalKeyAdapter("eia", "EIA_API_KEY"),
    ]
    return DataSourceRegistry({adapter.adapter_id: adapter for adapter in adapters})
