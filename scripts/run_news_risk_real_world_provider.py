from __future__ import annotations

import argparse
import html
import json
import os
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import quote_plus

import httpx
from pydantic import BaseModel, Field

from dossier_agent.config import get_settings
from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.data_sources import default_data_source_registry
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.workflow import WorkflowService


SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dashes}/{document}"
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
DEFAULT_SEC_USER_AGENT = "Dossier-Agent real-world eval contact@example.com"


class NewsRiskTask(BaseModel):
    task_id: str
    company: str
    ticker: str
    cik: str
    news_query: str
    question: str
    required_memo_terms: list[str] = Field(default_factory=list)
    min_evidence_items: int = 7
    max_citation_issue_count: int = 0


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
            return
        if tag in {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag in {"p", "div", "tr", "li"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def get_text(self) -> str:
        text = "".join(self._parts)
        text = html.unescape(text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()


def _strip_html(raw: str) -> str:
    parser = _HTMLTextParser()
    parser.feed(raw)
    return parser.get_text()


def _build_provider() -> OpenAIClient:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for real-world news/risk tests.")
    return OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        retry_backoff_seconds=settings.openai_retry_backoff_seconds,
        provider_profile=settings.provider_profile,
        reasoning_effort=settings.openai_reasoning_effort,
        audit_reasoning_effort=settings.openai_audit_reasoning_effort,
        response_cache_max_items=settings.openai_response_cache_max_items,
        cache_store=build_provider_cache_store(settings),
        pricing=load_pricing_config(settings.openai_provider_pricing_json),
    )


def _load_tasks(path: Path) -> list[NewsRiskTask]:
    return [NewsRiskTask.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _sec_headers() -> dict[str, str]:
    return {"User-Agent": os.getenv("SEC_USER_AGENT", DEFAULT_SEC_USER_AGENT)}


def _latest_10k_metadata(cik: str) -> dict[str, str]:
    response = httpx.get(SEC_SUBMISSIONS_URL.format(cik=cik), headers=_sec_headers(), timeout=30.0)
    response.raise_for_status()
    recent = response.json()["filings"]["recent"]
    for index, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][index]
            document = recent["primaryDocument"][index]
            return {
                "filing_date": recent["filingDate"][index],
                "accession_number": accession,
                "document": document,
                "url": SEC_ARCHIVES_URL.format(
                    cik_int=int(cik),
                    accession_no_dashes=accession.replace("-", ""),
                    document=document,
                ),
            }
    raise RuntimeError(f"No recent 10-K found for CIK {cik}.")


def _extract_item_1a_text(filing_html: str) -> str:
    text = _strip_html(filing_html)
    normalized = re.sub(r"\s+", " ", text)
    lower = normalized.lower()
    start_match = re.search(r"\bitem\s+1a\.?\s+risk factors\b", lower)
    if not start_match:
        start_match = re.search(r"\brisk factors\b", lower)
    if not start_match:
        raise RuntimeError("Could not locate Item 1A Risk Factors in filing.")
    end_match = re.search(r"\bitem\s+1b\.?\s+unresolved staff comments\b|\bitem\s+2\.?\s+properties\b", lower[start_match.end() :])
    end = start_match.end() + end_match.start() if end_match else min(len(normalized), start_match.start() + 40000)
    return normalized[start_match.start() : end].strip()


def _select_risk_paragraphs(item_1a_text: str, limit: int = 8) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", item_1a_text)
        if len(sentence.strip()) >= 80
    ]
    keywords = (
        "competition",
        "competitive",
        "supply",
        "demand",
        "regulatory",
        "macroeconomic",
        "cyber",
        "privacy",
        "manufacturing",
        "geopolitical",
        "customer",
        "depend",
        "risk",
    )
    selected: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(keyword in lowered for keyword in keywords):
            selected.append(sentence)
        if len(selected) >= limit:
            break
    return selected or sentences[:limit]


def _build_risk_source(task: NewsRiskTask) -> SourceInput:
    metadata = _latest_10k_metadata(task.cik)
    filing = httpx.get(metadata["url"], headers=_sec_headers(), timeout=30.0)
    filing.raise_for_status()
    risk_text = _extract_item_1a_text(filing.text)
    risk_paragraphs = _select_risk_paragraphs(risk_text)
    lines = [
        f"Official SEC 10-K Item 1A Risk Factors excerpt for {task.company} ({task.ticker}, CIK {task.cik}).",
        f"Filing date: {metadata['filing_date']}. Filing URL: {metadata['url']}.",
        "The following risk-factor excerpts were pulled live from the company's latest SEC 10-K filing.",
    ]
    for index, paragraph in enumerate(risk_paragraphs, start=1):
        lines.append(f"Risk factor excerpt {index}: {paragraph}")
    return SourceInput(type="text", label=f"Latest 10-K risk factors - {task.company}", content="\n\n".join(lines))


def _clean_news_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", _strip_html(text)).strip()


def _build_news_source(task: NewsRiskTask, limit: int = 8) -> SourceInput:
    url = GOOGLE_NEWS_RSS_URL.format(query=quote_plus(task.news_query))
    response = httpx.get(url, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    items = root.findall("./channel/item")[:limit]
    if not items:
        raise RuntimeError(f"No Google News RSS items found for query: {task.news_query}")
    lines = [
        f"Recent Google News RSS headlines for {task.company} ({task.ticker}).",
        f"RSS query: {task.news_query}. RSS URL: {url}.",
        "The following news items were pulled live from Google News RSS and should be treated as current market context, not audited filings.",
    ]
    for index, item in enumerate(items, start=1):
        title = _clean_news_text(item.findtext("title"))
        source = _clean_news_text(item.findtext("source")) or "Unknown source"
        pub_date = _clean_news_text(item.findtext("pubDate"))
        description = _clean_news_text(item.findtext("description"))
        link = _clean_news_text(item.findtext("link"))
        lines.append(
            f"News item {index}: {title}. Publisher: {source}. Published: {pub_date}. "
            f"Summary: {description}. Link: {link}"
        )
    return SourceInput(type="text", label=f"Recent news RSS - {task.company}", content="\n\n".join(lines))


def _sources_for_task(task: NewsRiskTask) -> list[SourceInput]:
    registry = default_data_source_registry()
    risk_source = registry.preview(
        {
            "adapter": "sec_10k_risk",
            "cik": task.cik,
            "company": task.company,
            "ticker": task.ticker,
        }
    )
    news_source = registry.preview(
        {
            "adapter": "google_news_rss",
            "query": task.news_query,
        }
    )
    return risk_source + news_source


def _resolve_actions(state) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_both",
                "user_rationale": "Real-world news and filings may reflect different contexts; keep both unless directly irreconcilable.",
            },
        )
        for conflict in state.conflicts
    ]


def _check_task(task: NewsRiskTask, final_state, elapsed_seconds: float) -> dict[str, Any]:
    memo = final_state.final_memo.markdown if final_state.final_memo else ""
    evidence_by_id = {item.id: item for item in final_state.evidence_items}
    checks = [
        {"name": "status_completed", "passed": final_state.status == "completed", "detail": f"status={final_state.status}"},
        {
            "name": "min_evidence_items",
            "passed": len(final_state.evidence_items) >= task.min_evidence_items,
            "detail": f"evidence_items={len(final_state.evidence_items)}",
        },
        {
            "name": "citation_integrity",
            "passed": len(final_state.citation_issues) <= task.max_citation_issue_count,
            "detail": f"citation_issues={len(final_state.citation_issues)}",
        },
        {
            "name": "required_memo_terms",
            "passed": all(term.lower() in memo.lower() for term in task.required_memo_terms),
            "detail": ", ".join(task.required_memo_terms) or "(none)",
        },
    ]
    trace_summary = summarize_trace(final_state.llm_trace)
    return {
        "task_id": task.task_id,
        "passed": all(check["passed"] for check in checks),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "summary": {
            "status": final_state.status,
            "evidence_items": len(final_state.evidence_items),
            "conflicts": len(final_state.conflicts),
            "citation_issues": len(final_state.citation_issues),
            "completed_calls": trace_summary["completed_calls"],
            "fallback_rate": trace_summary["fallback_rate"],
            "avg_duration_ms": trace_summary["avg_duration_ms"],
        },
        "checks": checks,
        "conflicts": [
            {
                "id": conflict.id,
                "item_a_id": conflict.item_a_id,
                "item_b_id": conflict.item_b_id,
                "claim_a": evidence_by_id[conflict.item_a_id].claim if conflict.item_a_id in evidence_by_id else "",
                "claim_b": evidence_by_id[conflict.item_b_id].claim if conflict.item_b_id in evidence_by_id else "",
                "reason": conflict.reason,
                "resolution": conflict.resolution,
            }
            for conflict in final_state.conflicts
        ],
        "sources": [
            {"label": source.label, "preview": source.content[:700]}
            for source in final_state.sources
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-world 10-K risk factor + news RSS provider tests.")
    parser.add_argument("--tasks-file", default="real_world_set/news_risk_tasks.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    settings = get_settings()
    print("== News + 10-K Risk Real-World Provider Suite ==")
    print(
        f"model={settings.openai_model} profile={settings.provider_profile} "
        f"reasoning_effort={settings.openai_reasoning_effort or 'default'} "
        f"audit_reasoning_effort={settings.openai_audit_reasoning_effort or 'default'}"
    )

    tasks = _load_tasks(Path(args.tasks_file))
    if args.limit:
        tasks = tasks[: args.limit]

    results: list[dict[str, Any]] = []
    suite_started = perf_counter()
    for task in tasks:
        print(f"\n-- {task.task_id} --")
        started = perf_counter()
        try:
            workflow = WorkflowService(
                repo=InMemoryRunRepository(),
                llm=_build_provider(),
                conflict_judge_workers=get_settings().conflict_judge_workers,
            )
            state = workflow.create_run(task.question, _sources_for_task(task))
            final_state = workflow.resume_run(state.run_id, actions=_resolve_actions(state), approved=True)
            result = _check_task(task, final_state, perf_counter() - started)
        except Exception as exc:
            result = {
                "task_id": task.task_id,
                "passed": False,
                "elapsed_seconds": round(perf_counter() - started, 2),
                "summary": {"status": "failed", "error": str(exc)},
                "checks": [{"name": "exception", "passed": False, "detail": str(exc)}],
                "sources": [],
            }
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        summary = result["summary"]
        print(
            f"{status} evidence={summary.get('evidence_items', '-')} conflicts={summary.get('conflicts', '-')} "
            f"citation_issues={summary.get('citation_issues', '-')} elapsed={result['elapsed_seconds']}s"
        )
        for check in result["checks"]:
            marker = "ok" if check["passed"] else "bad"
            print(f"  [{marker}] {check['name']}: {check['detail']}")
        for conflict in result.get("conflicts", []):
            print(
                f"  conflict {conflict['id']}: {conflict['item_a_id']} vs {conflict['item_b_id']} "
                f"- {conflict['reason']}"
            )
            print(f"    A: {conflict['claim_a'][:180]}")
            print(f"    B: {conflict['claim_b'][:180]}")
        for source in result.get("sources", []):
            print(f"  source={source['label']}")
            print(f"    {source['preview'][:260]}")

    passed = len([result for result in results if result["passed"]])
    report = {
        "model": settings.openai_model,
        "provider_profile": settings.provider_profile,
        "reasoning_effort": settings.openai_reasoning_effort or "default",
        "audit_reasoning_effort": settings.openai_audit_reasoning_effort or "default",
        "total_tasks": len(results),
        "passed_tasks": passed,
        "elapsed_seconds": round(perf_counter() - suite_started, 2),
        "results": results,
    }
    print("\n== Summary ==")
    print(f"passed={passed}/{len(results)} elapsed={report['elapsed_seconds']}s")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved={args.json_out}")

    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
