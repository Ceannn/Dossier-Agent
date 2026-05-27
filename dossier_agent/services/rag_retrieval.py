from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from dossier_agent.models import RagRetrievalConfig, RagRetrievalHit, RagRetrievalResult, SourceChunk


TOKEN_RE = re.compile(r"[A-Za-z]{1,10}|\$?\d+(?:\.\d+)?%?|20\d{2}|19\d{2}|[A-Z]{1,5}")
METRIC_TERMS: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "revenues", "sales"),
    "net_income": ("net income", "net loss", "net earnings"),
    "margin": ("margin", "gross margin", "operating margin"),
    "cash_flow": ("cash flow", "operating cash flow", "free cash flow"),
    "eps": ("eps", "earnings per share"),
    "risk": ("risk", "risk factor", "risk factors", "competition", "supply chain"),
    "litigation": ("lawsuit", "litigation", "investigation", "regulatory", "fda"),
    "macro": ("inflation", "unemployment", "gdp", "macro", "rate"),
}


def tokenize_finance(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text)
    merged = [token.lower().strip("$") for token in tokens if token.strip()]
    for phrase in ("net income", "cash flow", "risk factor", "risk factors", "gross margin", "operating margin"):
        if phrase in text.lower():
            merged.append(phrase.replace(" ", "_"))
    return merged


def infer_metric_family(text: str) -> str | None:
    lowered = text.lower()
    for family, terms in METRIC_TERMS.items():
        if any(term in lowered for term in terms):
            return family
    return None


def _query_years(query: str) -> set[int]:
    return {int(year) for year in re.findall(r"\b(19\d{2}|20\d{2})\b", query)}


def _normalize_scores(raw: dict[str, float]) -> dict[str, float]:
    if not raw:
        return {}
    values = list(raw.values())
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return {key: (1.0 if value > 0 else 0.0) for key, value in raw.items()}
    return {key: (value - low) / (high - low) for key, value in raw.items()}


def _source_trust_score(chunk: SourceChunk) -> float:
    source_type = str(chunk.metadata.get("source_type") or chunk.metadata.get("adapter") or "unknown").lower()
    if source_type in {"sec", "sec_10k", "sec_10k_risk", "sec_companyfacts", "official", "macro", "bls", "world_bank", "openfda"}:
        return 1.0
    if source_type in {"news", "google_news_rss", "news_rss"}:
        return 0.7
    if source_type in {"web", "url"}:
        return 0.5
    return 0.3


def _freshness_score(chunk: SourceChunk) -> float:
    year = chunk.fiscal_year
    if year is None:
        published_at = chunk.published_at or str(chunk.metadata.get("published_at") or "")
        match = re.search(r"\b(19\d{2}|20\d{2})\b", published_at)
        year = int(match.group(1)) if match else None
    if year is None:
        return 0.35
    current_year = datetime.now(timezone.utc).year
    age = max(0, current_year - year)
    return max(0.0, min(1.0, 1.0 - age * 0.12))


def _ticker_match_score(query: str, chunk: SourceChunk) -> float:
    ticker = (chunk.ticker or str(chunk.metadata.get("ticker") or "")).upper()
    if not ticker:
        return 0.0
    query_tokens = {token.upper().strip("$") for token in TOKEN_RE.findall(query)}
    return 1.0 if ticker in query_tokens else 0.0


def _period_match_score(query: str, chunk: SourceChunk) -> float:
    years = _query_years(query)
    if not years:
        return 0.0
    chunk_year = chunk.fiscal_year or chunk.metadata.get("fiscal_year") or chunk.metadata.get("year")
    try:
        return 1.0 if int(chunk_year) in years else 0.0
    except (TypeError, ValueError):
        return 0.0


def _metric_match_score(query: str, chunk: SourceChunk) -> float:
    query_metric = infer_metric_family(query)
    chunk_metric = chunk.metric_family or str(chunk.metadata.get("metric_family") or "") or infer_metric_family(chunk.text)
    if not query_metric or not chunk_metric:
        return 0.0
    return 1.0 if query_metric == chunk_metric else 0.0


def _bm25_scores(query: str, chunks: list[SourceChunk]) -> dict[str, float]:
    tokenized = [tokenize_finance(chunk.text) for chunk in chunks]
    query_tokens = tokenize_finance(query)
    try:
        from rank_bm25 import BM25Okapi  # type: ignore

        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(query_tokens)
        return {chunk.chunk_id: float(score) for chunk, score in zip(chunks, scores)}
    except Exception:
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(set(tokens))
        total_docs = max(len(tokenized), 1)
        query_counter = Counter(query_tokens)
        scores: dict[str, float] = {}
        avg_len = sum(len(tokens) for tokens in tokenized) / total_docs
        for chunk, tokens in zip(chunks, tokenized):
            counts = Counter(tokens)
            score = 0.0
            doc_len = max(len(tokens), 1)
            for token, qf in query_counter.items():
                if token not in counts:
                    continue
                idf = math.log(1 + (total_docs - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5))
                tf = counts[token]
                denom = tf + 1.5 * (1 - 0.75 + 0.75 * doc_len / max(avg_len, 1))
                score += idf * ((tf * 2.5) / denom) * qf
            scores[chunk.chunk_id] = score
        return scores


def _dense_scores(query: str, chunks: list[SourceChunk]) -> tuple[dict[str, float], str]:
    texts = [chunk.text for chunk in chunks]
    if not texts:
        return {}, "tfidf-fallback"
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(tokenizer=tokenize_finance, lowercase=False, token_pattern=None, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([query, *texts])
        scores = cosine_similarity(matrix[0], matrix[1:]).flatten()
        return {chunk.chunk_id: float(score) for chunk, score in zip(chunks, scores)}, "tfidf-fallback"
    except Exception:
        query_tokens = set(tokenize_finance(query))
        scores = {}
        for chunk in chunks:
            chunk_tokens = set(tokenize_finance(chunk.text))
            scores[chunk.chunk_id] = len(query_tokens & chunk_tokens) / max(len(query_tokens | chunk_tokens), 1)
        return scores, "token-overlap-fallback"


def _diversity_scores(candidate_ids: list[str], chunk_by_id: dict[str, SourceChunk]) -> dict[str, float]:
    by_source_seen: defaultdict[str, int] = defaultdict(int)
    scores: dict[str, float] = {}
    for chunk_id in candidate_ids:
        source = chunk_by_id[chunk_id].source_uri
        scores[chunk_id] = max(0.0, 1.0 - by_source_seen[source] * 0.25)
        by_source_seen[source] += 1
    return scores


def retrieve(query: str, chunks: list[SourceChunk], config: RagRetrievalConfig | None = None) -> RagRetrievalResult:
    started = time.perf_counter()
    cfg = config or RagRetrievalConfig()
    if not chunks:
        return RagRetrievalResult(query=query, mode=cfg.mode, hits=[], model_name="none", latency_ms=0.0)

    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    bm25_raw = _bm25_scores(query, chunks)
    dense_raw, model_name = _dense_scores(query, chunks)
    bm25_scores = _normalize_scores(bm25_raw)
    dense_scores = _normalize_scores(dense_raw)

    bm25_ranked = sorted(chunks, key=lambda chunk: bm25_scores.get(chunk.chunk_id, 0.0), reverse=True)[: cfg.bm25_top_k]
    dense_ranked = sorted(chunks, key=lambda chunk: dense_scores.get(chunk.chunk_id, 0.0), reverse=True)[: cfg.dense_top_k]
    candidate_ids: list[str] = []
    if cfg.mode == "bm25":
        candidate_ids = [chunk.chunk_id for chunk in bm25_ranked]
    elif cfg.mode == "dense":
        candidate_ids = [chunk.chunk_id for chunk in dense_ranked]
    else:
        for chunk in [*bm25_ranked, *dense_ranked]:
            if chunk.chunk_id not in candidate_ids:
                candidate_ids.append(chunk.chunk_id)

    diversity = _diversity_scores(candidate_ids, chunk_by_id)
    hits: list[RagRetrievalHit] = []
    for chunk_id in candidate_ids:
        chunk = chunk_by_id[chunk_id]
        source_trust = _source_trust_score(chunk)
        freshness = _freshness_score(chunk)
        ticker_match = _ticker_match_score(query, chunk)
        period_match = _period_match_score(query, chunk)
        metric_match = _metric_match_score(query, chunk)
        dense_score = dense_scores.get(chunk_id, 0.0)
        bm25_score = bm25_scores.get(chunk_id, 0.0)
        if cfg.mode == "bm25":
            hybrid_score = bm25_score
        elif cfg.mode == "dense":
            hybrid_score = dense_score
        else:
            hybrid_score = (
                cfg.alpha * dense_score
                + (1 - cfg.alpha) * bm25_score
                + cfg.source_trust_weight * source_trust
                + cfg.freshness_weight * freshness
                + cfg.ticker_match_weight * ticker_match
                + cfg.period_match_weight * period_match
                + cfg.metric_match_weight * metric_match
            )
        parent_text = chunk.parent_text if cfg.use_parent_child else None
        hits.append(
            RagRetrievalHit(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=round(hybrid_score, 6),
                bm25_score=round(bm25_score, 6),
                dense_score=round(dense_score, 6),
                hybrid_score=round(hybrid_score, 6),
                source_trust_score=source_trust,
                freshness_score=round(freshness, 6),
                ticker_match_score=ticker_match,
                period_match_score=period_match,
                metric_match_score=metric_match,
                diversity_score=diversity.get(chunk_id, 0.0),
                parent_id=chunk.parent_id,
                parent_text=parent_text,
                source_uri=chunk.source_uri,
                source_type=str(chunk.metadata.get("source_type") or chunk.metadata.get("adapter") or "unknown"),
                section=chunk.section,
                metadata=dict(chunk.metadata),
            )
        )

    hits.sort(key=lambda hit: (hit.score, hit.source_trust_score, hit.metric_match_score), reverse=True)
    latency_ms = (time.perf_counter() - started) * 1000
    return RagRetrievalResult(
        query=query,
        mode=cfg.mode,
        hits=hits[: cfg.top_k],
        model_name=model_name,
        latency_ms=round(latency_ms, 3),
        metadata={
            "bm25_backend": "rank_bm25_or_fallback",
            "dense_backend": model_name,
            "candidate_count": len(candidate_ids),
            "config": cfg.model_dump(),
        },
    )


def retrieve_hits(query: str, chunks: list[SourceChunk], config: RagRetrievalConfig | None = None) -> list[RagRetrievalHit]:
    return retrieve(query, chunks, config).hits
