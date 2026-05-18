from __future__ import annotations

from collections import defaultdict
from typing import Any

from dossier_agent.models import ProviderCallRecord, ProviderUsageSummary


def _percent(part: int, whole: int) -> float:
    if whole <= 0:
        return 0.0
    return round((part / whole) * 100.0, 2)


def _bucket() -> dict[str, Any]:
    return {
        "call_count": 0,
        "cache_hits": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": None,
    }


def _add(bucket: dict[str, Any], record: ProviderCallRecord) -> None:
    bucket["call_count"] += 1
    if record.cache_status == "hit":
        bucket["cache_hits"] += 1
    bucket["prompt_tokens"] += record.prompt_tokens or 0
    bucket["completion_tokens"] += record.completion_tokens or 0
    bucket["total_tokens"] += record.total_tokens or 0
    if record.estimated_cost_usd is not None:
        bucket["estimated_cost_usd"] = round((bucket["estimated_cost_usd"] or 0.0) + record.estimated_cost_usd, 8)


def summarize_provider_usage(scope: str, records: list[ProviderCallRecord]) -> ProviderUsageSummary:
    by_model = defaultdict(_bucket)
    by_stage = defaultdict(_bucket)
    by_cache_status = defaultdict(_bucket)
    total_cost: float | None = None

    for record in records:
        _add(by_model[record.model], record)
        _add(by_stage[record.stage or "unknown"], record)
        _add(by_cache_status[record.cache_status], record)
        if record.estimated_cost_usd is not None:
            total_cost = round((total_cost or 0.0) + record.estimated_cost_usd, 8)

    call_count = len(records)
    cache_hits = sum(1 for record in records if record.cache_status == "hit")
    cache_misses = sum(1 for record in records if record.cache_status == "miss")
    return ProviderUsageSummary(
        scope=scope,
        call_count=call_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cache_hit_rate=_percent(cache_hits, call_count),
        prompt_tokens=sum(record.prompt_tokens or 0 for record in records),
        completion_tokens=sum(record.completion_tokens or 0 for record in records),
        total_tokens=sum(record.total_tokens or 0 for record in records),
        estimated_cost_usd=total_cost,
        by_model=dict(by_model),
        by_stage=dict(by_stage),
        by_cache_status=dict(by_cache_status),
    )
