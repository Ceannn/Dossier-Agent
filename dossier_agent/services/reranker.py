from __future__ import annotations

from collections import defaultdict

from dossier_agent.models import RagRetrievalHit


def rerank(query: str, hits: list[RagRetrievalHit], *, top_k: int | None = None) -> list[RagRetrievalHit]:
    source_counts: defaultdict[str, int] = defaultdict(int)
    ranked: list[RagRetrievalHit] = []
    for hit in sorted(hits, key=lambda item: item.hybrid_score, reverse=True):
        diversity_score = max(0.0, 1.0 - source_counts[hit.source_uri] * 0.3)
        source_counts[hit.source_uri] += 1
        period_penalty = 0.12 if _query_has_period(query) and hit.period_match_score == 0 else 0.0
        score = (
            0.50 * hit.hybrid_score
            + 0.15 * hit.source_trust_score
            + 0.10 * hit.ticker_match_score
            + 0.10 * hit.period_match_score
            + 0.10 * hit.metric_match_score
            + 0.05 * diversity_score
            - period_penalty
        )
        reasons: list[str] = []
        if hit.source_trust_score >= 1.0:
            reasons.append("official source")
        elif hit.source_trust_score >= 0.7:
            reasons.append("news source")
        if hit.ticker_match_score:
            reasons.append("ticker match")
        if hit.period_match_score:
            reasons.append("period match")
        elif period_penalty:
            reasons.append("wrong or missing period")
        if hit.metric_match_score:
            reasons.append("metric family match")
        if diversity_score < 1.0:
            reasons.append("source diversity penalty")
        updated = hit.model_copy(
            update={
                "rerank_score": round(max(score, 0.0), 6),
                "score": round(max(score, 0.0), 6),
                "diversity_score": round(diversity_score, 6),
                "rerank_reason": "; ".join(reasons) or "hybrid score baseline",
            }
        )
        ranked.append(updated)

    ranked.sort(key=lambda item: (item.rerank_score if item.rerank_score is not None else item.score, item.source_trust_score), reverse=True)
    return ranked[:top_k] if top_k is not None else ranked


def _query_has_period(query: str) -> bool:
    return any(marker in query.lower() for marker in ("202", "201", "fy", "q1", "q2", "q3", "q4", "year", "quarter"))


class RuleBasedReranker:
    def rerank(self, query: str, hits: list[RagRetrievalHit], *, top_k: int | None = None) -> list[RagRetrievalHit]:
        return rerank(query, hits, top_k=top_k)
