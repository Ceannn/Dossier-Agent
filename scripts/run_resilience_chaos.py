from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from dossier_agent.models import AlignmentCheck, EvidenceItem, ReviewAction, SourceInput, SubQuestion
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.workflow import WorkflowService


@dataclass(slots=True)
class ChaosProfile:
    name: str
    fail_plan: bool = False
    fail_conflict_judge: bool = False
    fail_generate_section: bool = False
    phantom_citation_section: bool = False
    fail_repair: bool = False
    expected_min_fallbacks: int = 0
    expected_min_conflicts: int = 0


class ChaosLLMClient:
    provider_mode = "chaos"
    provider_model = "chaos-fake-llm"
    provider_profile = "resilience"

    def __init__(self, profile: ChaosProfile) -> None:
        self.profile = profile
        self.inner = FakeLLMClient()

    def plan(self, question: str, sources_summary: str) -> list[SubQuestion]:
        if self.profile.fail_plan:
            raise RuntimeError("Injected planner failure.")
        return self.inner.plan(question, sources_summary)

    def structure_extraction(self, extraction_text: str, sub_question_id: str) -> list[dict[str, str]]:
        return self.inner.structure_extraction(extraction_text, sub_question_id)

    def judge_conflict(self, claim_a: str, claim_b: str, source_a: str, source_b: str) -> dict[str, Any]:
        if self.profile.fail_conflict_judge:
            raise RuntimeError("Injected conflict judge failure.")
        return self.inner.judge_conflict(claim_a, claim_b, source_a, source_b)

    def generate_section(self, section_input: dict[str, Any]) -> str:
        if self.profile.fail_generate_section:
            raise RuntimeError("Injected section generation failure.")
        if self.profile.phantom_citation_section:
            title = section_input["section"]["title"]
            return f"## {title}\n\nThis provider output intentionally cites missing evidence. [E999]\n"
        return self.inner.generate_section(section_input)

    def repair_memo(
        self,
        question: str,
        memo: str,
        approved_items: list[EvidenceItem],
        issues: list[dict[str, str]],
    ) -> str:
        if self.profile.fail_repair:
            raise RuntimeError("Injected repair failure.")
        return self.inner.repair_memo(question, memo, approved_items, issues)

    def judge_alignment(self, claim: str, evidence: EvidenceItem) -> AlignmentCheck:
        return self.inner.judge_alignment(claim, evidence)


CHAOS_PROFILES = [
    ChaosProfile(
        name="planner_down_uses_default_plan",
        fail_plan=True,
        expected_min_fallbacks=1,
        expected_min_conflicts=1,
    ),
    ChaosProfile(
        name="conflict_judge_down_deterministic_guardrail_survives",
        fail_conflict_judge=True,
        expected_min_fallbacks=1,
        expected_min_conflicts=1,
    ),
    ChaosProfile(
        name="section_generation_down_deterministic_sections_ship",
        fail_generate_section=True,
        expected_min_fallbacks=5,
        expected_min_conflicts=1,
    ),
    ChaosProfile(
        name="phantom_citations_are_rejected_and_rewritten",
        phantom_citation_section=True,
        expected_min_fallbacks=5,
        expected_min_conflicts=1,
    ),
    ChaosProfile(
        name="compound_provider_degradation_still_completes",
        fail_plan=True,
        fail_conflict_judge=True,
        fail_generate_section=True,
        fail_repair=True,
        expected_min_fallbacks=6,
        expected_min_conflicts=1,
    ),
]


def _load_demo_payload() -> tuple[str, list[SourceInput]]:
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(source) for source in payload["sources"]]


def _resolve_actions(state) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Chaos test keeps the first side so resilience can be evaluated after explicit review.",
            },
        )
        for conflict in state.conflicts
    ]


def _run_profile(profile: ChaosProfile) -> dict[str, Any]:
    question, sources = _load_demo_payload()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=ChaosLLMClient(profile), conflict_judge_workers=4)
    started = perf_counter()
    try:
        state = workflow.create_run(question, sources)
        final_state = workflow.resume_run(state.run_id, actions=_resolve_actions(state), approved=True)
        summary = summarize_trace(final_state.llm_trace)
        checks = [
            {
                "name": "status_completed",
                "passed": final_state.status == "completed",
                "detail": f"status={final_state.status}",
            },
            {
                "name": "citation_clean",
                "passed": len(final_state.citation_issues) == 0,
                "detail": f"citation_issues={len(final_state.citation_issues)}",
            },
            {
                "name": "min_conflicts",
                "passed": len(final_state.conflicts) >= profile.expected_min_conflicts,
                "detail": f"conflicts={len(final_state.conflicts)} expected_min={profile.expected_min_conflicts}",
            },
            {
                "name": "min_fallbacks",
                "passed": summary["fallback_count"] >= profile.expected_min_fallbacks,
                "detail": f"fallback_count={summary['fallback_count']} expected_min={profile.expected_min_fallbacks}",
            },
        ]
        return {
            "profile": profile.name,
            "passed": all(check["passed"] for check in checks),
            "elapsed_seconds": round(perf_counter() - started, 2),
            "summary": {
                "status": final_state.status,
                "evidence_items": len(final_state.evidence_items),
                "conflicts": len(final_state.conflicts),
                "citation_issues": len(final_state.citation_issues),
                "fallback_count": summary["fallback_count"],
                "fallback_rate": summary["fallback_rate"],
                "health": summary["health"],
            },
            "checks": checks,
        }
    except Exception as exc:
        return {
            "profile": profile.name,
            "passed": False,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "summary": {"status": "failed", "error": str(exc)},
            "checks": [{"name": "exception", "passed": False, "detail": str(exc)}],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local provider-failure chaos tests.")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    print("== Resilience Chaos Suite ==")
    results = []
    started = perf_counter()
    for profile in CHAOS_PROFILES:
        result = _run_profile(profile)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        summary = result["summary"]
        print(
            f"{status} {profile.name} elapsed={result['elapsed_seconds']}s "
            f"status={summary.get('status')} conflicts={summary.get('conflicts', '-')} "
            f"citation_issues={summary.get('citation_issues', '-')} fallbacks={summary.get('fallback_count', '-')}"
        )
        for check in result["checks"]:
            marker = "ok" if check["passed"] else "bad"
            print(f"  [{marker}] {check['name']}: {check['detail']}")

    passed = len([result for result in results if result["passed"]])
    report = {
        "total_profiles": len(results),
        "passed_profiles": passed,
        "elapsed_seconds": round(perf_counter() - started, 2),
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
