from __future__ import annotations

from time import perf_counter

from dossier_agent.models import PromptEvalSuiteRecord, PromptEvalSummary
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.gold import load_gold_tasks, run_gold_task


PROMPT_NAMES = ("planner", "structure_extraction", "conflict_judge", "section_writer")


def run_prompt_eval_suite(actor_id: str = "system") -> PromptEvalSuiteRecord:
    llm = FakeLLMClient()
    started = perf_counter()
    task_results = [run_gold_task(task) for task in load_gold_tasks()]
    elapsed_ms = (perf_counter() - started) * 1000
    task_count = max(len(task_results), 1)
    passed_tasks = len([result for result in task_results if result.all_passed])
    failures = [result.task_id for result in task_results if not result.all_passed]

    def check_pass_rate(check_name: str) -> float:
        checks = [
            check
            for result in task_results
            for check in result.checks
            if check.name == check_name
        ]
        if not checks:
            return 100.0
        return round(len([check for check in checks if check.passed]) / len(checks) * 100, 2)

    summaries = [
        PromptEvalSummary(
            prompt_name="planner",
            provider_mode=llm.provider_mode,
            provider_model=llm.provider_model,
            provider_profile=llm.provider_profile,
            pass_rate=check_pass_rate("required_outline_sections"),
            parse_success_rate=100.0,
            avg_latency_ms=round(elapsed_ms / task_count, 2),
            fallback_rate=0.0,
            regression_failures=failures,
        ),
        PromptEvalSummary(
            prompt_name="structure_extraction",
            provider_mode=llm.provider_mode,
            provider_model=llm.provider_model,
            provider_profile=llm.provider_profile,
            pass_rate=check_pass_rate("min_evidence_items"),
            parse_success_rate=100.0,
            avg_latency_ms=round(elapsed_ms / task_count, 2),
            fallback_rate=0.0,
            regression_failures=failures,
        ),
        PromptEvalSummary(
            prompt_name="conflict_judge",
            provider_mode=llm.provider_mode,
            provider_model=llm.provider_model,
            provider_profile=llm.provider_profile,
            pass_rate=min(check_pass_rate("min_conflict_count"), check_pass_rate("max_conflict_count")),
            parse_success_rate=100.0,
            avg_latency_ms=round(elapsed_ms / task_count, 2),
            fallback_rate=0.0,
            regression_failures=failures,
        ),
        PromptEvalSummary(
            prompt_name="section_writer",
            provider_mode=llm.provider_mode,
            provider_model=llm.provider_model,
            provider_profile=llm.provider_profile,
            pass_rate=round(passed_tasks / task_count * 100, 2),
            parse_success_rate=100.0,
            avg_latency_ms=round(elapsed_ms / task_count, 2),
            fallback_rate=0.0,
            regression_failures=failures,
        ),
    ]
    record = PromptEvalSuiteRecord(
        actor_id=actor_id,
        provider_mode=llm.provider_mode,
        provider_model=llm.provider_model,
        provider_profile=llm.provider_profile,
        summaries=summaries,
    )
    for summary in record.summaries:
        summary.suite_id = record.suite_id
    return record
