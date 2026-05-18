from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable
from time import perf_counter

from dossier_agent.models import ConflictPair, ConflictRecommendation, EvidenceItem
from dossier_agent.services.llm import LLMClient
from dossier_agent.services.analysis import assess_source_reliability


STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "was",
    "were",
    "are",
    "has",
    "have",
    "had",
    "company",
    "management",
    "analyst",
    "commentary",
    "report",
    "reported",
    "note",
    "says",
    "said",
    "states",
    "state",
    "year",
    "annual",
    "late",
    "strong",
    "same",
    "also",
    "into",
    "after",
    "before",
    "once",
    "remains",
    "remain",
    "represented",
    "because",
    "material",
    "headline",
    "underlying",
    "core",
    "total",
    "improvement",
    "improved",
    "essentially",
}

METRIC_FAMILIES: dict[str, set[str]] = {
    "revenue": {"revenue", "revenues", "sales"},
    "income": {"income", "earnings", "profit", "profits", "loss"},
    "operating_income": {"operating income", "operating loss"},
    "margin": {"margin", "margins", "profitability"},
    "retention": {"retention", "installed", "durable"},
    "concentration": {"concentration", "account", "accounts", "customer", "customers"},
    "competition": {"competitive", "competitors", "competition", "pressure", "market", "segment"},
    "product": {"product", "products", "workflow", "automation", "launch", "launched", "adoption"},
    "bookings": {"bookings", "pipeline", "expansion", "renewals", "renewal"},
}

GENERIC_TOPIC_TOKENS = {
    "company",
    "management",
    "analyst",
    "commentary",
    "report",
    "note",
    "business",
    "demand",
    "growth",
    "revenue",
    "income",
    "earnings",
    "profit",
    "margin",
    "retention",
    "risk",
    "pressure",
    "competition",
    "product",
}
NEGATIVE_MARKERS = {"flat", "declined", "down", "fell", "weakened", "weaker"}
POSITIVE_MARKERS = {"grew", "increased", "rose", "improved", "up", "stronger"}
REVENUE_MOVEMENT_MARKERS = NEGATIVE_MARKERS | POSITIVE_MARKERS | {"growth", "demand", "sales"}
HALF_MARKERS = {"first half", "second half", "1h", "2h"}
QUARTER_MARKERS = {"q1", "q2", "q3", "q4"}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS and not token.isdigit()
    }


def _metric_text(text: str) -> str:
    return re.sub(r"\b(?:news item|risk factor excerpt)\s+\d+\s*:\s*", "", text, flags=re.IGNORECASE)


def _numbers(text: str) -> set[str]:
    values: set[str] = set()
    metric_text = _metric_text(text)
    for match in re.finditer(r"\$?\d+(?:\.\d+)?%?", metric_text):
        token = match.group(0)
        bare = token.lstrip("$").rstrip("%")
        tail = metric_text[match.end() : match.end() + 16].lower()
        is_year = bool(re.fullmatch(r"(?:19|20)\d{2}", bare))
        is_metric_value = (
            token.startswith("$")
            or token.endswith("%")
            or bool(re.match(r"\s*(?:million|billion|trillion)\b", tail))
        )
        if is_year or not is_metric_value:
            continue
        values.add(token)
    return values


def _has_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase)}\b", text))


def _metric_families(item: EvidenceItem) -> set[str]:
    lowered = item.claim.lower()
    tokens = _tokens(item.claim)
    families: set[str] = set()
    if tokens & {"revenue", "revenues", "sales"}:
        families.add("revenue")
    if _has_phrase(lowered, "net income") or tokens & {"earnings", "profit", "profits", "loss"}:
        families.add("income")
    if _has_phrase(lowered, "operating income") or _has_phrase(lowered, "operating loss"):
        families.add("operating_income")
    for family, keywords in METRIC_FAMILIES.items():
        if family in {"revenue", "income", "operating_income", "concentration"}:
            continue
        if tokens & keywords:
            families.add(family)
    concentration_signal = (
        "concentration" in tokens
        or "account" in tokens
        or "accounts" in tokens
        or "represented" in tokens
        or bool(re.search(r"\bcustomers?\s+represented\b", lowered))
        or bool(re.search(r"\bannual revenue\b", lowered) and tokens & {"customer", "customers", "account", "accounts"})
    )
    if concentration_signal:
        families.add("concentration")
    if "concentration" in families and "revenue" in families and not (tokens & REVENUE_MOVEMENT_MARKERS):
        families.remove("revenue")
    return families


def metric_families(item: EvidenceItem) -> set[str]:
    return _metric_families(item)


def _topic_tokens(item: EvidenceItem) -> set[str]:
    return {
        token
        for token in _tokens(item.claim)
        if token not in GENERIC_TOPIC_TOKENS and token not in METRIC_FAMILIES
    }


def _time_markers(text: str) -> set[str]:
    lowered = text.lower()
    markers = set(re.findall(r"\b(?:19|20)\d{2}\b", lowered))
    markers |= {marker for marker in QUARTER_MARKERS if marker in lowered}
    markers |= {marker for marker in HALF_MARKERS if marker in lowered}
    if re.search(r"\b(?:fy|fiscal year|annual|full year)\s*(?:19|20)?\d{0,2}\b", lowered):
        markers.add("annual")
    if "next year" in lowered:
        markers.add("next_year")
    if "future" in lowered:
        markers.add("future")
    if "later" in lowered:
        markers.add("later")
    return markers


def _has_period_granularity(markers: set[str], granularities: set[str]) -> bool:
    return bool(markers & granularities)


def _same_timeframe(item_a: EvidenceItem, item_b: EvidenceItem) -> bool:
    markers_a = _time_markers(item_a.claim)
    markers_b = _time_markers(item_b.claim)
    if not markers_a or not markers_b:
        return _future_looking(item_a.claim) == _future_looking(item_b.claim)
    quarter_a = _has_period_granularity(markers_a, QUARTER_MARKERS)
    quarter_b = _has_period_granularity(markers_b, QUARTER_MARKERS)
    half_a = _has_period_granularity(markers_a, HALF_MARKERS)
    half_b = _has_period_granularity(markers_b, HALF_MARKERS)
    annual_a = "annual" in markers_a
    annual_b = "annual" in markers_b
    if quarter_a != quarter_b:
        return False
    shared_years = {marker for marker in markers_a & markers_b if re.fullmatch(r"(?:19|20)\d{2}", marker)}
    if half_a != half_b and not shared_years:
        return False
    if (annual_a != annual_b) and (quarter_a or quarter_b or half_a or half_b):
        return False
    return bool(markers_a & markers_b)


def _likely_same_topic(item_a: EvidenceItem, item_b: EvidenceItem) -> bool:
    families_a = _metric_families(item_a)
    families_b = _metric_families(item_b)
    shared_families = families_a & families_b
    if not shared_families:
        return False
    if shared_families <= {"competition", "product"}:
        return bool(_topic_tokens(item_a) & _topic_tokens(item_b)) or len(shared_families) > 1
    if "concentration" in shared_families and shared_families == {"concentration"}:
        return True
    topic_overlap = _topic_tokens(item_a) & _topic_tokens(item_b)
    return bool(topic_overlap) or "revenue" in shared_families or "margin" in shared_families


def _future_looking(text: str) -> bool:
    return bool(
        re.search(r"\b(?:may|could|might|future|2025|next year|later)\b", text.lower())
    )


def future_looking(text: str) -> bool:
    return _future_looking(text)


def _deterministic_conflict(item_a: EvidenceItem, item_b: EvidenceItem) -> str | None:
    if not (_metric_families(item_a) & _metric_families(item_b)):
        return None
    if not _same_timeframe(item_a, item_b):
        return None
    nums_a = _numbers(item_a.claim)
    nums_b = _numbers(item_b.claim)
    shared_tokens = _tokens(item_a.claim) & _tokens(item_b.claim)
    if shared_tokens and nums_a and nums_b and nums_a != nums_b:
        return "Claims use different quantitative values for the same topic."
    a_tokens = _tokens(item_a.claim)
    b_tokens = _tokens(item_b.claim)
    if (a_tokens & NEGATIVE_MARKERS and b_tokens & POSITIVE_MARKERS) or (
        a_tokens & POSITIVE_MARKERS and b_tokens & NEGATIVE_MARKERS
    ):
        return "Claims describe opposite directional movement for the same topic."
    return None


def conflict_feature_summary(item_a: EvidenceItem, item_b: EvidenceItem) -> dict[str, object]:
    families = sorted(_metric_families(item_a) & _metric_families(item_b))
    nums_a = _numbers(item_a.claim)
    nums_b = _numbers(item_b.claim)
    a_tokens = _tokens(item_a.claim)
    b_tokens = _tokens(item_b.claim)
    directional_opposition = bool(
        (a_tokens & NEGATIVE_MARKERS and b_tokens & POSITIVE_MARKERS)
        or (b_tokens & NEGATIVE_MARKERS and a_tokens & POSITIVE_MARKERS)
    )
    quantitative_mismatch = bool((_tokens(item_a.claim) & _tokens(item_b.claim)) and nums_a and nums_b and nums_a != nums_b)
    same_timeframe = _same_timeframe(item_a, item_b)
    topic_guess = ", ".join(sorted(_topic_tokens(item_a) & _topic_tokens(item_b))[:3]) or (", ".join(families) if families else "general")
    return {
        "topic_guess": topic_guess,
        "metric_family": families,
        "same_timeframe": same_timeframe,
        "directional_opposition": directional_opposition,
        "quantitative_mismatch": quantitative_mismatch,
    }


def recommend_conflict_resolution(item_a: EvidenceItem, item_b: EvidenceItem) -> ConflictRecommendation:
    source_a = assess_source_reliability(item_a.source)
    source_b = assess_source_reliability(item_b.source)
    rank = {"primary": 3, "secondary": 2, "commentary": 1, "unknown": 0}
    rank_a = rank[source_a.reliability_label]
    rank_b = rank[source_b.reliability_label]

    if rank_a > rank_b:
        return ConflictRecommendation(
            suggested_resolution="keep_a",
            rationale=f"{item_a.id} comes from a more reliable source classification ({source_a.reliability_label}).",
            confidence=0.78,
        )
    if rank_b > rank_a:
        return ConflictRecommendation(
            suggested_resolution="keep_b",
            rationale=f"{item_b.id} comes from a more reliable source classification ({source_b.reliability_label}).",
            confidence=0.78,
        )

    nums_a = _numbers(item_a.claim)
    nums_b = _numbers(item_b.claim)
    if nums_a and not nums_b:
        return ConflictRecommendation(
            suggested_resolution="keep_a",
            rationale=f"{item_a.id} provides a more specific quantitative statement than {item_b.id}.",
            confidence=0.68,
        )
    if nums_b and not nums_a:
        return ConflictRecommendation(
            suggested_resolution="keep_b",
            rationale=f"{item_b.id} provides a more specific quantitative statement than {item_a.id}.",
            confidence=0.68,
        )

    return ConflictRecommendation(
        suggested_resolution="manual_review",
        rationale="Both sides require human judgment; no strong automatic preference is available.",
        confidence=0.35,
    )


def detect_conflicts(
    evidence_items: list[EvidenceItem],
    llm: LLMClient,
    trace: Callable[[dict], None] | None = None,
    judge_workers: int = 1,
) -> list[ConflictPair]:
    conflicts: list[ConflictPair] = []
    detected: list[tuple[int, EvidenceItem, EvidenceItem, str]] = []
    judge_candidates: list[tuple[int, EvidenceItem, EvidenceItem]] = []
    pair_index = 0
    for index, item_a in enumerate(evidence_items):
        for item_b in evidence_items[index + 1 :]:
            if not _likely_same_topic(item_a, item_b):
                continue
            reason = _deterministic_conflict(item_a, item_b)
            if reason:
                detected.append((pair_index, item_a, item_b, reason))
            else:
                judge_candidates.append((pair_index, item_a, item_b))
            pair_index += 1

    def judge_pair(candidate: tuple[int, EvidenceItem, EvidenceItem]) -> tuple[int, EvidenceItem, EvidenceItem, bool, str, dict]:
        candidate_index, item_a, item_b = candidate
        started = perf_counter()
        try:
            verdict = llm.judge_conflict(
                item_a.claim,
                item_b.claim,
                f"{item_a.source.uri} {item_a.source.location or ''}".strip(),
                f"{item_b.source.uri} {item_b.source.location or ''}".strip(),
            )
            return (
                candidate_index,
                item_a,
                item_b,
                bool(verdict.get("is_conflicting")),
                verdict.get("reason", "") or "",
                {
                    "stage": "evidence_assembly",
                    "operation": "judge_conflict",
                    "status": "success",
                    "duration_ms": (perf_counter() - started) * 1000,
                    "detail": f"Judged conflict pair {item_a.id}/{item_b.id}.",
                    "metadata": {
                        "item_a_id": item_a.id,
                        "item_b_id": item_b.id,
                        "item_a_sub_question_id": item_a.sub_question_id,
                        "item_b_sub_question_id": item_b.sub_question_id,
                        "is_conflicting": bool(verdict.get("is_conflicting")),
                    },
                },
            )
        except Exception:
            return (
                candidate_index,
                item_a,
                item_b,
                False,
                "",
                {
                    "stage": "evidence_assembly",
                    "operation": "judge_conflict",
                    "status": "fallback",
                    "duration_ms": (perf_counter() - started) * 1000,
                    "detail": f"Conflict judge failed for pair {item_a.id}/{item_b.id}; treating as non-conflicting.",
                    "fallback_used": True,
                    "metadata": {"item_a_id": item_a.id, "item_b_id": item_b.id},
                },
            )

    judge_results: list[tuple[int, EvidenceItem, EvidenceItem, bool, str, dict]] = []
    if judge_candidates:
        workers = max(1, min(judge_workers, len(judge_candidates)))
        if workers == 1:
            judge_results = [judge_pair(candidate) for candidate in judge_candidates]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(judge_pair, candidate) for candidate in judge_candidates]
                judge_results = [future.result() for future in as_completed(futures)]

    for _, _, _, _, _, trace_payload in sorted(judge_results, key=lambda result: result[0]):
        if trace is not None:
            trace(trace_payload)

    for candidate_index, item_a, item_b, is_conflicting, reason, _ in judge_results:
        if is_conflicting:
            detected.append((candidate_index, item_a, item_b, reason or "Claims conflict."))

    for counter, (_, item_a, item_b, reason) in enumerate(sorted(detected, key=lambda item: item[0]), start=1):
        conflicts.append(
                ConflictPair(
                    id=f"CP{counter}",
                    item_a_id=item_a.id,
                    item_b_id=item_b.id,
                    reason=reason or "Claims conflict.",
                )
        )
        item_a.conflicts_with.append(item_b.id)
        item_b.conflicts_with.append(item_a.id)
    return conflicts
