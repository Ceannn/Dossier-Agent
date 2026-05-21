from __future__ import annotations

import json
import re
import hashlib
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Protocol

from dossier_agent.models import AlignmentCheck, EvidenceItem, ProviderCallRecord, ProviderReplayRecord, SubQuestion
from dossier_agent.services.provider_cache import ProviderCacheStore, estimate_cost_usd
from dossier_agent.services.provider_replay import ProviderReplayStore


class LLMClient(Protocol):
    def plan(self, question: str, sources_summary: str) -> list[SubQuestion]: ...

    def structure_extraction(self, extraction_text: str, sub_question_id: str) -> list[dict[str, str]]: ...

    def judge_conflict(self, claim_a: str, claim_b: str, source_a: str, source_b: str) -> dict[str, Any]: ...

    def generate_section(self, section_input: dict[str, Any]) -> str: ...

    def repair_memo(
        self,
        question: str,
        memo: str,
        approved_items: list[EvidenceItem],
        issues: list[dict[str, str]],
    ) -> str: ...

    def judge_alignment(
        self,
        claim: str,
        evidence: EvidenceItem,
    ) -> AlignmentCheck: ...


def extract_json_blob(text: str) -> Any:
    fenced = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [pos for pos in (start_obj, start_arr) if pos != -1]
    if not starts:
        raise ValueError("No JSON content found in model response.")
    start = min(starts)
    end_obj = text.rfind("}")
    end_arr = text.rfind("]")
    end = max(end_obj, end_arr)
    if end == -1 or end < start:
        raise ValueError("Incomplete JSON content in model response.")
    return json.loads(text[start : end + 1])


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_seconds: float = 20,
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.75,
        provider_profile: str = "balanced",
        reasoning_effort: str | None = None,
        audit_reasoning_effort: str | None = None,
        response_cache_max_items: int = 512,
        cache_store: ProviderCacheStore | None = None,
        pricing: dict[str, dict[str, float]] | None = None,
        replay_store: ProviderReplayStore | None = None,
        provider_replay_mode: str = "off",
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIClient.")
        from openai import OpenAI

        client_kwargs: dict[str, str] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(timeout=timeout_seconds, **client_kwargs)
        self.model = model
        self.max_retries = max(max_retries, 0)
        self.retry_backoff_seconds = max(retry_backoff_seconds, 0.0)
        self.provider_profile = provider_profile
        self.reasoning_effort = reasoning_effort
        self.audit_reasoning_effort = audit_reasoning_effort or reasoning_effort
        self.response_cache_max_items = max(response_cache_max_items, 0)
        self._response_cache: OrderedDict[str, str] = OrderedDict()
        self._response_cache_lock = Lock()
        self._provider_records: list[ProviderCallRecord] = []
        self._provider_records_lock = Lock()
        self.cache_store = cache_store
        self.pricing = pricing or {}
        self.replay_store = replay_store
        self.provider_replay_mode = provider_replay_mode.lower().strip()
        self.provider_mode = "openai-compatible"
        self.provider_model = model

    def _cache_key(self, system_prompt: str, user_prompt: str, reasoning_effort: str | None) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "provider_profile": self.provider_profile,
                "reasoning_effort": reasoning_effort or "",
                "system": system_prompt,
                "user": user_prompt,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _provider_request_hash(self, system_prompt: str, user_prompt: str, reasoning_effort: str | None) -> str:
        return self._cache_key(system_prompt, user_prompt, reasoning_effort)

    def _get_cached_response(self, cache_key: str) -> str | None:
        if self.cache_store is not None:
            cached = self.cache_store.get(cache_key)
            if cached is not None:
                return cached
        if self.response_cache_max_items <= 0:
            return None
        with self._response_cache_lock:
            cached = self._response_cache.get(cache_key)
            if cached is None:
                return None
            self._response_cache.move_to_end(cache_key)
            return cached

    def _store_cached_response(self, cache_key: str, response: str) -> None:
        if self.cache_store is not None:
            self.cache_store.set(cache_key, response)
            return
        if self.response_cache_max_items <= 0:
            return
        with self._response_cache_lock:
            self._response_cache[cache_key] = response
            self._response_cache.move_to_end(cache_key)
            while len(self._response_cache) > self.response_cache_max_items:
                self._response_cache.popitem(last=False)

    def _record_provider_call(self, record: ProviderCallRecord) -> None:
        with self._provider_records_lock:
            self._provider_records.append(record)

    def pop_provider_call_record(self) -> ProviderCallRecord | None:
        with self._provider_records_lock:
            if not self._provider_records:
                return None
            return self._provider_records.pop(0)

    def cache_stats(self):
        if self.cache_store is not None:
            return self.cache_store.stats()
        from dossier_agent.models import ProviderCacheStats

        return ProviderCacheStats(backend="memory", entries=len(self._response_cache))

    def replay_stats(self):
        from dossier_agent.models import ProviderReplayStats

        if self.replay_store is None:
            return ProviderReplayStats(backend="off", mode="off")
        stats = self.replay_store.stats()
        stats.mode = self.provider_replay_mode if self.provider_replay_mode in {"off", "record", "replay"} else "off"  # type: ignore[assignment]
        return stats

    def _usage_tokens(self, usage: Any) -> tuple[int | None, int | None, int | None]:
        if usage is None:
            return None, None, None
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
        return prompt_tokens, completion_tokens, total_tokens

    def _chat(self, system_prompt: str, user_prompt: str, reasoning_effort: str | None = None) -> str:
        effective_reasoning_effort = reasoning_effort or self.reasoning_effort
        cache_key = self._cache_key(system_prompt, user_prompt, effective_reasoning_effort)
        request_hash = self._provider_request_hash(system_prompt, user_prompt, effective_reasoning_effort)
        started = time.perf_counter()
        if self.provider_replay_mode == "replay":
            replay_record = self.replay_store.get(request_hash) if self.replay_store is not None else None
            if replay_record is None:
                self._record_provider_call(
                    ProviderCallRecord(
                        model=self.model,
                        cache_status="bypass",
                        duration_ms=(time.perf_counter() - started) * 1000,
                        status="error",
                        error=f"Provider replay miss for request_hash={request_hash}",
                    )
                )
                raise RuntimeError(f"Provider replay miss for request_hash={request_hash}")
            self._record_provider_call(
                ProviderCallRecord(
                    model=self.model,
                    cache_status="hit",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    prompt_tokens=replay_record.prompt_tokens,
                    completion_tokens=replay_record.completion_tokens,
                    total_tokens=replay_record.total_tokens,
                    estimated_cost_usd=replay_record.estimated_cost_usd,
                    status="success",
                )
            )
            return replay_record.response_text

        cached = self._get_cached_response(cache_key)
        if cached is not None:
            self._record_provider_call(
                ProviderCallRecord(
                    model=self.model,
                    cache_status="hit",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    status="success",
                )
            )
            return cached

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                request_kwargs: dict[str, Any] = {}
                if effective_reasoning_effort:
                    request_kwargs["reasoning_effort"] = effective_reasoning_effort
                response = self._client.chat.completions.create(
                    model=self.model,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **request_kwargs,
                )
                content = response.choices[0].message.content or ""
                self._store_cached_response(cache_key, content)
                prompt_tokens, completion_tokens, total_tokens = self._usage_tokens(getattr(response, "usage", None))
                estimated_cost = estimate_cost_usd(
                    self.pricing,
                    self.model,
                    prompt_tokens,
                    completion_tokens,
                )
                if self.provider_replay_mode == "record" and self.replay_store is not None:
                    self.replay_store.record(
                        ProviderReplayRecord(
                            request_hash=request_hash,
                            model=self.model,
                            provider_profile=self.provider_profile,
                            reasoning_effort=effective_reasoning_effort or "",
                            response_text=content,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            estimated_cost_usd=estimated_cost,
                        )
                    )
                self._record_provider_call(
                    ProviderCallRecord(
                        model=self.model,
                        cache_status="miss" if self.cache_store is not None or self.response_cache_max_items > 0 else "bypass",
                        duration_ms=(time.perf_counter() - started) * 1000,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        estimated_cost_usd=estimated_cost,
                        status="success",
                    )
                )
                return content
            except Exception as exc:  # pragma: no cover - exercised through integration/smoke usage
                last_error = exc
                if attempt >= self.max_retries:
                    break
                if self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * (attempt + 1))
        assert last_error is not None
        self._record_provider_call(
            ProviderCallRecord(
                model=self.model,
                cache_status="miss" if self.cache_store is not None or self.response_cache_max_items > 0 else "bypass",
                duration_ms=(time.perf_counter() - started) * 1000,
                status="error",
                error=str(last_error),
            )
        )
        raise last_error

    def _truncate(self, text: str, max_chars: int) -> str:
        normalized = text.strip()
        if len(normalized) <= max_chars:
            return normalized
        return normalized[: max_chars - 32].rstrip() + "\n...[truncated for provider budget]..."

    def _compact_sources_summary(self, sources_summary: str) -> str:
        limit = 2800 if self.provider_profile == "fast" else 5200
        return self._truncate(sources_summary, limit)

    def _compact_extraction(self, extraction_text: str) -> str:
        limit = 2200 if self.provider_profile == "fast" else 4200
        return self._truncate(extraction_text, limit)

    def _limit_section_payload(self, section_input: dict[str, Any]) -> dict[str, Any]:
        limited = json.loads(json.dumps(section_input))
        section = limited.get("section", {})
        approved_evidence = section.get("approved_evidence", [])
        resolved_conflicts = section.get("resolved_conflicts", [])
        evidence_limit = 4 if self.provider_profile == "fast" else 7
        conflict_limit = 1 if self.provider_profile == "fast" else 3
        section["approved_evidence"] = approved_evidence[:evidence_limit]
        compact_conflicts: list[dict[str, Any]] = []
        for conflict in resolved_conflicts[:conflict_limit]:
            compact_conflicts.append(
                {
                    "conflict_id": conflict.get("conflict_id"),
                    "reason": self._truncate(str(conflict.get("reason", "")), 180),
                    "user_rationale": self._truncate(str(conflict.get("user_rationale", "")), 220),
                    "items": conflict.get("items", [])[:2],
                }
            )
        section["resolved_conflicts"] = compact_conflicts
        limited["summary"] = self._truncate(str(limited.get("summary", "")), 500 if self.provider_profile == "fast" else 900)
        return limited

    def plan(self, question: str, sources_summary: str) -> list[SubQuestion]:
        from dossier_agent.prompts import PLAN_PROMPT

        raw = self._chat(
            PLAN_PROMPT,
            f"Question:\n{question}\n\nAvailable text sources:\n{self._compact_sources_summary(sources_summary)}",
        )
        payload = extract_json_blob(raw)
        items = payload["sub_questions"][:3]
        return [SubQuestion.model_validate(item) for item in items]

    def structure_extraction(self, extraction_text: str, sub_question_id: str) -> list[dict[str, str]]:
        from dossier_agent.prompts import STRUCTURE_PROMPT

        raw = self._chat(
            STRUCTURE_PROMPT,
            f"Sub-question: {sub_question_id}\n\nExtraction:\n{self._compact_extraction(extraction_text)}",
        )
        payload = extract_json_blob(raw)
        return payload.get("items", [])

    def judge_conflict(self, claim_a: str, claim_b: str, source_a: str, source_b: str) -> dict[str, Any]:
        from dossier_agent.prompts import CONFLICT_PROMPT

        raw = self._chat(
            CONFLICT_PROMPT,
            (
                f"Claim A: {claim_a}\nSource A: {source_a}\n\n"
                f"Claim B: {claim_b}\nSource B: {source_b}"
            ),
            reasoning_effort=self.audit_reasoning_effort,
        )
        return extract_json_blob(raw)

    def generate_section(self, section_input: dict[str, Any]) -> str:
        from dossier_agent.prompts import SECTION_MEMO_PROMPT

        section_input = self._limit_section_payload(section_input)
        section = section_input["section"]
        guidance = section.get("guidance", {})
        evidence_block = "\n".join(
            f"- [{item['id']}] {item['claim']} (Source: {item['source']})"
            for item in section.get("approved_evidence", [])
        ) or "(No approved evidence mapped to this section.)"
        conflicts = section.get("resolved_conflicts", [])
        conflict_block = "\n".join(
            (
                f"- Conflict ID: {conflict['conflict_id']}\n"
                f"  Reason: {conflict.get('reason', '')}\n"
                + "\n".join(
                    f"  - [{item['id']}] {item['claim']} ({item['resolution']})"
                    for item in conflict.get("items", [])
                )
                + f"\n  User rationale: {conflict.get('user_rationale', '')}"
            )
            for conflict in conflicts
        ) or "(No resolved conflicts for this section.)"
        guidance_block = "\n".join(
            [f"Writing goal: {guidance.get('writing_goal', '')}"]
            + [f"- {move}" for move in guidance.get("required_moves", [])]
        ).strip() or "(No extra section guidance.)"
        return self._chat(
            SECTION_MEMO_PROMPT,
            (
                f"Question:\n{section_input['question']}\n\n"
                f"Summary:\n{section_input['summary']}\n\n"
                f"Section ID: {section['id']}\n"
                f"Section title: {section['title']}\n"
                f"Section description: {section['description']}\n\n"
                f"Section-specific guidance:\n{guidance_block}\n\n"
                f"Approved evidence:\n{evidence_block}\n\n"
                f"Resolved conflicts:\n{conflict_block}\n\n"
                "Output contract:\n"
                "- Return Markdown for this section only.\n"
                "- Start with the exact supplied section heading.\n"
                "- Use 2 or 3 short paragraphs maximum.\n"
                "- In Executive Summary and Recommendation, the first sentence must state a decision stance.\n"
                "- Do not mention evidence IDs that are not listed above.\n"
                "- Do not restate discarded claims as viable alternatives."
            ),
        )

    def repair_memo(
        self,
        question: str,
        memo: str,
        approved_items: list[EvidenceItem],
        issues: list[dict[str, str]],
    ) -> str:
        from dossier_agent.prompts import REPAIR_PROMPT

        evidence_block = "\n".join(
            f"[{item.id}] {item.claim} | {item.verbatim}" for item in approved_items
        )
        evidence_block = self._truncate(evidence_block, 2200 if self.provider_profile == "fast" else 4200)
        issues_block = json.dumps(issues, ensure_ascii=False, indent=2)
        return self._chat(
            REPAIR_PROMPT,
            (
                f"Question:\n{question}\n\nCurrent memo:\n{memo}\n\n"
                f"Approved evidence:\n{evidence_block}\n\nIssues:\n{issues_block}"
            ),
        )

    def judge_alignment(
        self,
        claim: str,
        evidence: EvidenceItem,
    ) -> AlignmentCheck:
        from dossier_agent.prompts import ALIGNMENT_PROMPT

        raw = self._chat(
            ALIGNMENT_PROMPT,
            (
                f"Claim from memo: {claim}\n"
                f"Citation ID: {evidence.id}\n"
                f"Evidence claim: {evidence.claim}\n"
                f"Evidence verbatim: {evidence.verbatim}\n"
                f"Evidence source: {evidence.source.uri}"
                + (f" ({evidence.source.location})" if evidence.source.location else "")
            ),
            reasoning_effort=self.audit_reasoning_effort,
        )
        payload = extract_json_blob(raw)
        return AlignmentCheck(
            claim=claim,
            citation_id=evidence.id,
            alignment=payload["alignment"],
            explanation=payload.get("explanation", ""),
            source_uri=evidence.source.uri,
        )
