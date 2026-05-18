from __future__ import annotations

from collections import Counter

from dossier_agent.models import LLMTraceEvent, utcnow


def _avg(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def _percent(part: int, whole: int) -> float:
    if whole <= 0:
        return 0.0
    return round((part / whole) * 100.0, 2)


def summarize_trace(events: list[LLMTraceEvent]) -> dict:
    completed = [event for event in events if event.status != "started"]
    durations = [event.duration_ms for event in completed if event.duration_ms is not None]
    by_stage = Counter(event.stage for event in completed)
    by_operation = Counter(f"{event.stage}:{event.operation}" for event in completed)
    fallback_count = sum(1 for event in completed if event.status == "fallback" or event.fallback_used)
    error_count = sum(1 for event in completed if event.status == "error")
    success_count = sum(1 for event in completed if event.status == "success")
    skipped_count = sum(1 for event in completed if event.status == "skipped")
    cache_hits = sum(1 for event in completed if event.metadata.get("cache_status") == "hit")
    cache_misses = sum(1 for event in completed if event.metadata.get("cache_status") == "miss")
    token_usage = [event.metadata.get("token_usage") or {} for event in completed]
    estimated_costs = [
        event.metadata.get("estimated_cost_usd")
        for event in completed
        if event.metadata.get("estimated_cost_usd") is not None
    ]
    slowest = max(
        (event for event in completed if event.duration_ms is not None),
        key=lambda event: event.duration_ms or 0.0,
        default=None,
    )

    if not completed:
        health = "unknown"
    else:
        unstable_rate = (fallback_count + error_count) / len(completed)
        avg_duration = _avg([duration for duration in durations if duration is not None])
        if unstable_rate >= 0.3 or error_count > 0:
            health = "unstable"
        elif unstable_rate >= 0.1 or avg_duration >= 8000:
            health = "degraded"
        else:
            health = "healthy"

    return {
        "generated_at": utcnow().isoformat(),
        "health": health,
        "total_trace_events": len(events),
        "completed_calls": len(completed),
        "success_count": success_count,
        "fallback_count": fallback_count,
        "error_count": error_count,
        "skipped_count": skipped_count,
        "fallback_rate": _percent(fallback_count, len(completed)),
        "error_rate": _percent(error_count, len(completed)),
        "avg_duration_ms": _avg([duration for duration in durations if duration is not None]),
        "total_duration_ms": round(sum(duration for duration in durations if duration is not None), 2),
        "provider_cache_hits": cache_hits,
        "provider_cache_misses": cache_misses,
        "provider_cache_hit_rate": _percent(cache_hits, cache_hits + cache_misses),
        "prompt_tokens": sum(int(usage.get("prompt_tokens") or 0) for usage in token_usage),
        "completion_tokens": sum(int(usage.get("completion_tokens") or 0) for usage in token_usage),
        "total_tokens": sum(int(usage.get("total_tokens") or 0) for usage in token_usage),
        "estimated_cost_usd": round(sum(float(cost) for cost in estimated_costs), 8) if estimated_costs else None,
        "slowest_call": {
            "stage": slowest.stage,
            "operation": slowest.operation,
            "duration_ms": round(slowest.duration_ms or 0.0, 2),
            "detail": slowest.detail,
        }
        if slowest
        else None,
        "stage_counts": dict(by_stage),
        "operation_counts": dict(by_operation),
    }
