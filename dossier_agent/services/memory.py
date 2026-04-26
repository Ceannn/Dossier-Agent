from __future__ import annotations

import re

from dossier_agent.models import MemorySuggestion, RunState


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 3 and token not in {"this", "that", "with", "from", "about", "provided"}
    }


def _overlap(a: str, b: str) -> float:
    left = _tokens(a)
    right = _tokens(b)
    if not left or not right:
        return 0.0
    return len(left & right) / max(len(left | right), 1)


def build_memory_suggestions(current: RunState, history: list[RunState]) -> list[MemorySuggestion]:
    suggestions: list[MemorySuggestion] = []
    current_claims = " ".join(item.claim for item in current.evidence_items)
    for past in history:
        if past.run_id == current.run_id:
            continue
        if past.status not in {"completed", "awaiting_review"}:
            continue
        question_similarity = _overlap(current.question, past.question)
        claim_similarity = _overlap(current_claims, " ".join(item.claim for item in past.evidence_items))
        confidence = round(max(question_similarity, claim_similarity), 2)
        if confidence < 0.08:
            continue

        resolved = [conflict for conflict in past.conflicts if conflict.resolution != "unresolved"]
        if resolved:
            conflict = resolved[0]
            suggestions.append(
                MemorySuggestion(
                    type="resolved_conflict",
                    related_run_id=past.run_id,
                    related_conflict_id=conflict.id,
                    rationale=(
                        f"Past run resolved a similar conflict as {conflict.resolution}. "
                        f"Rationale: {conflict.resolution_rationale or 'No rationale recorded.'}"
                    ),
                    confidence=confidence,
                )
            )
        if past.final_memo and any(item.source.uri == current_item.source.uri for item in past.evidence_items for current_item in current.evidence_items):
            suggestions.append(
                MemorySuggestion(
                    type="source_reliability",
                    related_run_id=past.run_id,
                    rationale="A source URI in this run appeared in a prior reviewed memo.",
                    confidence=max(confidence, 0.2),
                )
            )
        if len(suggestions) >= 5:
            break

    if current.llm_trace:
        fallback_count = len([event for event in current.llm_trace if event.fallback_used])
        if fallback_count:
            suggestions.append(
                MemorySuggestion(
                    type="provider_performance",
                    related_run_id=current.run_id,
                    rationale=f"This run used fallback behavior {fallback_count} time(s); inspect diagnostics before relying on generated prose.",
                    confidence=0.75,
                )
            )
    return suggestions[:6]
