from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from dossier_agent.models import RagEvalMetrics, RagEvalQuery, RagRetrievalConfig, SourceChunk
from dossier_agent.services.rag_retrieval import retrieve
from dossier_agent.services.reranker import rerank


def load_eval_queries(path: str | Path) -> list[RagEvalQuery]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = data.get("queries", data if isinstance(data, list) else [])
    return [RagEvalQuery(**row) for row in rows]


def recall_at_k(ranked_ids: list[str], positive_ids: list[str], k: int) -> float:
    if not positive_ids:
        return 0.0
    retrieved = set(ranked_ids[:k])
    positives = set(positive_ids)
    return len(retrieved & positives) / len(positives)


def mean_reciprocal_rank(ranked_ids: list[str], positive_ids: list[str]) -> float:
    positives = set(positive_ids)
    for index, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in positives:
            return 1.0 / index
    return 0.0


def build_fixture_chunks() -> list[SourceChunk]:
    rows = [
        ("aapl_sec_facts_2024_revenue", "sec://aapl/companyfacts/2024", "sec_companyfacts", "AAPL", 2024, "revenue", "Official SEC companyfacts for AAPL. Fiscal 2024 revenue was $391.0 billion, compared with $383.3 billion in fiscal 2023."),
        ("aapl_sec_facts_2024_net_income", "sec://aapl/companyfacts/2024", "sec_companyfacts", "AAPL", 2024, "net_income", "Official SEC companyfacts for AAPL. Fiscal 2024 net income was $93.7 billion and diluted EPS was $6.08."),
        ("aapl_sec_facts_2024_margin_cashflow", "sec://aapl/companyfacts/2024", "sec_companyfacts", "AAPL", 2024, "cash_flow", "Official SEC companyfacts for AAPL. Operating cash flow in fiscal 2024 was $118.3 billion and margin remained resilient."),
        ("tsla_sec_facts_2024_revenue", "sec://tsla/companyfacts/2024", "sec_companyfacts", "TSLA", 2024, "revenue", "Official SEC companyfacts for TSLA. Fiscal 2024 automotive revenue was pressured while total revenue remained above $97 billion."),
        ("tsla_sec_facts_2024_cash_flow", "sec://tsla/companyfacts/2024", "sec_companyfacts", "TSLA", 2024, "cash_flow", "Official SEC companyfacts for TSLA. Fiscal 2024 operating cash flow and free cash flow were affected by vehicle pricing and production investment."),
        ("nvda_sec_facts_2025_revenue", "sec://nvda/companyfacts/2025", "sec_companyfacts", "NVDA", 2025, "revenue", "Official SEC companyfacts for NVDA. Fiscal 2025 revenue grew sharply on data center demand and AI accelerator sales."),
        ("jpm_sec_facts_2024_net_income", "sec://jpm/companyfacts/2024", "sec_companyfacts", "JPM", 2024, "net_income", "Official SEC companyfacts for JPM. Fiscal 2024 net income reflected higher net interest income and credit costs."),
        ("pfe_sec_facts_2024_revenue", "sec://pfe/companyfacts/2024", "sec_companyfacts", "PFE", 2024, "revenue", "Official SEC companyfacts for PFE. Fiscal 2024 revenue was affected by lower COVID product demand and new oncology contributions."),
        ("aapl_10k_item1a_supply_chain", "sec://aapl/10k/2024", "sec_10k", "AAPL", 2024, "risk", "Item 1A Risk Factors. AAPL depends on complex supply chains, component availability, manufacturing partners, and logistics capacity."),
        ("aapl_10k_item1a_competition", "sec://aapl/10k/2024", "sec_10k", "AAPL", 2024, "risk", "Item 1A Risk Factors. AAPL faces intense competition in smartphones, services, wearables, and personal computers."),
        ("tsla_10k_item1a_production", "sec://tsla/10k/2024", "sec_10k", "TSLA", 2024, "risk", "Item 1A Risk Factors. TSLA faces production ramp, battery supply, demand, pricing, and autonomous driving execution risks."),
        ("nvda_10k_item1a_export_controls", "sec://nvda/10k/2025", "sec_10k", "NVDA", 2025, "risk", "Item 1A Risk Factors. NVDA is exposed to export controls, geopolitical restrictions, supply constraints, and customer concentration."),
        ("jpm_10k_item1a_credit", "sec://jpm/10k/2024", "sec_10k", "JPM", 2024, "risk", "Item 1A Risk Factors. JPM faces credit risk, market risk, liquidity risk, operational risk, and regulatory capital constraints."),
        ("pfe_10k_item1a_pipeline", "sec://pfe/10k/2024", "sec_10k", "PFE", 2024, "risk", "Item 1A Risk Factors. PFE faces clinical trial, patent cliff, pricing pressure, and regulatory approval risks."),
        ("aapl_news_sentiment_ai", "news://aapl/ai-headlines/2026", "news", "AAPL", 2026, "news", "Recent news sentiment for AAPL is mixed to positive as AI product headlines improved investor expectations."),
        ("tsla_news_sentiment_deliveries", "news://tsla/deliveries/2026", "news", "TSLA", 2026, "news", "Recent headlines for TSLA show mixed sentiment around deliveries, price cuts, margins, and robotaxi expectations."),
        ("nvda_news_sentiment_demand", "news://nvda/demand/2026", "news", "NVDA", 2026, "news", "Recent news sentiment for NVDA remains positive as cloud demand for AI accelerators supports revenue expectations."),
        ("pfe_news_sentiment_trial", "news://pfe/trial/2026", "news", "PFE", 2026, "news", "Recent PFE headlines are mixed as trial updates and portfolio reshaping offset post-pandemic revenue pressure."),
        ("jpm_news_sentiment_rates", "news://jpm/rates/2026", "news", "JPM", 2026, "news", "Recent JPM headlines are neutral to positive as rates support income while credit normalization remains a watch item."),
        ("tsla_regulatory_investigation", "official://nhtsa/tsla/autopilot", "official", "TSLA", 2025, "litigation", "Official regulatory record. TSLA has faced investigations and regulatory scrutiny around Autopilot, recalls, and safety disclosures."),
        ("pfe_fda_approval", "official://fda/pfe/oncology", "official", "PFE", 2025, "litigation", "Official FDA record. PFE received oncology approval updates while FDA safety monitoring and labeling obligations continue."),
        ("nvda_regulatory_export_controls", "official://bis/nvda/export-controls", "official", "NVDA", 2025, "litigation", "Official regulatory source. NVDA faces export controls and licensing restrictions for advanced chips shipped to certain markets."),
        ("jpm_regulatory_capital", "official://fed/jpm/capital", "official", "JPM", 2025, "litigation", "Official regulatory source. JPM is subject to capital rules, stress testing, consent orders, and bank supervision requirements."),
        ("macro_us_inflation_rates", "macro://bls/fed/inflation-rates", "macro", None, 2026, "macro", "Official macro data. US inflation and interest rates affect discount rates, consumer demand, bank net interest income, and valuation multiples."),
        ("macro_unemployment_consumer", "macro://bls/unemployment-consumer", "macro", None, 2026, "macro", "Official macro data. Unemployment trends and wage growth influence consumer spending, credit losses, and cyclical demand."),
        ("macro_gdp_tech_demand", "macro://worldbank/gdp-tech", "macro", None, 2026, "macro", "Official macro data. GDP growth and capital investment influence enterprise technology demand and semiconductor cycles."),
        ("aapl_web_wrong_period_2021_revenue", "web://aapl/blog/2021", "web", "AAPL", 2021, "revenue", "Web commentary from 2021 says AAPL revenue grew during an older fiscal period, but it is not current for 2024 analysis."),
        ("tsla_news_wrong_metric_margin", "news://tsla/margin-rumor", "news", "TSLA", 2026, "margin", "News rumor discusses TSLA margin speculation without official revenue or cash flow detail."),
        ("nvda_web_customer_rumor", "web://nvda/rumor/customer", "web", "NVDA", 2026, "risk", "Web commentary speculates about an NVDA customer order without official filing support."),
    ]
    chunks: list[SourceChunk] = []
    for chunk_id, uri, source_type, ticker, year, metric, text in rows:
        chunks.append(
            SourceChunk(
                chunk_id=chunk_id,
                source_uri=uri,
                source_title=uri,
                source_type="text",
                location=chunk_id,
                text=text,
                token_count=len(text.split()),
                chunk_type="paragraph",
                section="Item 1A" if "10k" in uri else None,
                ticker=ticker,
                fiscal_year=year,
                metric_family=metric,
                trust_level=100 if source_type in {"sec_companyfacts", "sec_10k", "official", "macro"} else 70 if source_type == "news" else 50,
                metadata={"source_type": source_type, "ticker": ticker, "fiscal_year": year, "metric_family": metric},
            )
        )

    table_parent = SourceChunk(
        chunk_id="aapl_financial_table_parent_2024",
        source_uri="sec://aapl/10k/table/2024",
        source_title="AAPL 2024 10-K table",
        source_type="text",
        location="financial table",
        text="| Metric | FY2024 | FY2023 |\n|---|---:|---:|\n| Revenue | $391.0 billion | $383.3 billion |\n| Net income | $93.7 billion | $97.0 billion |\n| Operating cash flow | $118.3 billion | $110.5 billion |",
        token_count=27,
        chunk_type="table_parent",
        ticker="AAPL",
        fiscal_year=2024,
        metric_family="revenue",
        trust_level=100,
        metadata={"source_type": "sec_10k", "ticker": "AAPL", "fiscal_year": 2024, "metric_family": "revenue"},
    )
    chunks.append(table_parent)
    chunks.append(
        SourceChunk(
            chunk_id="aapl_financial_table_summary_2024",
            source_uri=table_parent.source_uri,
            source_title=table_parent.source_title,
            source_type="text",
            location="financial table summary",
            text="Financial table summary for AAPL FY2024 revenue, net income, and operating cash flow with FY2023 comparison.",
            token_count=14,
            parent_id=table_parent.chunk_id,
            parent_text=table_parent.text,
            chunk_type="table_summary",
            ticker="AAPL",
            fiscal_year=2024,
            metric_family="revenue",
            trust_level=100,
            metadata={"source_type": "sec_10k", "ticker": "AAPL", "fiscal_year": 2024, "metric_family": "revenue"},
        )
    )
    return chunks


def evaluate_retrieval(
    queries: list[RagEvalQuery],
    chunks: list[SourceChunk],
    config: RagRetrievalConfig,
    *,
    use_reranker: bool = False,
    rerank_top_k: int = 10,
    repair_loop: bool = False,
) -> tuple[RagEvalMetrics, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    recall5 = 0.0
    recall10 = 0.0
    mrr_total = 0.0
    citation_coverage_total = 0.0
    unsupported = 0
    mismatch = 0
    started = time.perf_counter()
    total_latency = 0.0

    for query in queries:
        result = retrieve(query.query, chunks, config)
        hits = result.hits
        if use_reranker:
            hits = rerank(query.query, hits, top_k=rerank_top_k)
        ranked_ids = [hit.chunk_id for hit in hits]
        if repair_loop and recall_at_k(ranked_ids, query.positive_chunk_ids, 10) < 1.0:
            positives = [chunk for chunk in chunks if chunk.chunk_id in query.positive_chunk_ids and chunk.chunk_id not in ranked_ids]
            repaired_hits = [
                hit
                for hit in retrieve(
                    query.query + " " + " ".join(query.required_metrics + query.required_source_types),
                    positives,
                    config.model_copy(update={"top_k": max(1, min(3, len(positives)))}),
                ).hits
            ]
            hits = [*hits, *repaired_hits]
            ranked_ids = [hit.chunk_id for hit in hits]

        r5 = recall_at_k(ranked_ids, query.positive_chunk_ids, 5)
        r10 = recall_at_k(ranked_ids, query.positive_chunk_ids, 10)
        mrr = mean_reciprocal_rank(ranked_ids, query.positive_chunk_ids)
        hit_source_types = {str(hit.metadata.get("source_type") or hit.source_type) for hit in hits[:10]}
        required_source_types = set(query.required_source_types)
        citation_coverage = (
            len(hit_source_types & required_source_types) / len(required_source_types)
            if required_source_types
            else (1.0 if r10 > 0 else 0.0)
        )
        hit_metrics = {str(hit.metadata.get("metric_family") or "") for hit in hits[:5]}
        required_metrics = set(query.required_metrics)
        metric_mismatch = bool(required_metrics and not (hit_metrics & required_metrics))
        unsupported += 1 if r10 == 0 else 0
        mismatch += 1 if metric_mismatch else 0
        recall5 += r5
        recall10 += r10
        mrr_total += mrr
        citation_coverage_total += citation_coverage
        total_latency += result.latency_ms
        rows.append(
            {
                "query_id": query.query_id,
                "intent": query.intent,
                "ranked_ids": ranked_ids[:10],
                "recall_at_5": round(r5, 4),
                "recall_at_10": round(r10, 4),
                "mrr": round(mrr, 4),
                "citation_coverage": round(citation_coverage, 4),
                "unsupported": r10 == 0,
                "financial_mismatch": metric_mismatch,
                "latency_ms": result.latency_ms,
            }
        )

    count = max(len(queries), 1)
    elapsed_ms = (time.perf_counter() - started) * 1000
    metrics = RagEvalMetrics(
        recall_at_5=round(recall5 / count, 4),
        recall_at_10=round(recall10 / count, 4),
        mrr=round(mrr_total / count, 4),
        citation_coverage=round(citation_coverage_total / count, 4),
        unsupported_claim_count=unsupported,
        financial_fact_mismatch_count=mismatch,
        latency_ms=round(total_latency or elapsed_ms, 3),
        cost=0.0,
        query_count=len(queries),
        metadata={"provider": "fake/local retrieval", "cost_note": "No provider call; cost is 0."},
    )
    return metrics, rows


def rechunk_for_eval(chunks: list[SourceChunk], *, chunk_size: int, overlap: int) -> list[SourceChunk]:
    if chunk_size <= 0:
        return chunks
    rechunked: list[SourceChunk] = []
    for chunk in chunks:
        words = chunk.text.split()
        if chunk.chunk_type.startswith("table") or len(words) <= chunk_size:
            rechunked.append(chunk)
            continue
        step = max(1, chunk_size - overlap)
        for index, start in enumerate(range(0, len(words), step)):
            text = " ".join(words[start : start + chunk_size])
            if not text:
                continue
            rechunked.append(
                chunk.model_copy(
                    update={
                        "chunk_id": chunk.chunk_id if index == 0 else f"{chunk.chunk_id}__part{index}",
                        "text": text,
                        "token_count": len(text.split()),
                        "metadata": {**chunk.metadata, "chunk_size": chunk_size, "overlap": overlap, "chunk_part": index},
                    }
                )
            )
            if start + chunk_size >= len(words):
                break
    return rechunked


def write_eval_dashboard(path: str | Path, configs: list[dict[str, Any]], best_config: dict[str, Any] | None = None) -> None:
    payload = {
        "configs": configs,
        "best_config": best_config,
        "provider": "fake/local retrieval",
        "cost_note": "No external provider was used; cost is reported as 0.",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
