from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.workflow import WorkflowService


class GoldCitationExpectation(BaseModel):
    max_issue_count: int = 0


class GoldExpected(BaseModel):
    min_evidence_items: int = 1
    min_conflict_count: int = 0
    max_conflict_count: int | None = None
    required_outline_sections: list[str] = Field(default_factory=list)
    citation_integrity: GoldCitationExpectation = Field(default_factory=GoldCitationExpectation)
    required_phrases: list[str] = Field(default_factory=list)


class GoldTask(BaseModel):
    task_id: str
    question: str
    sources: list[SourceInput]
    expected: GoldExpected


class GoldCheckResult(BaseModel):
    name: str
    passed: bool
    detail: str


class GoldTaskResult(BaseModel):
    task_id: str
    all_passed: bool
    checks: list[GoldCheckResult]
    summary: dict[str, int | str]


class GoldRegressionResult(BaseModel):
    llm_mode: str = "fake"
    total_tasks: int
    passed_tasks: int
    results: list[GoldTaskResult]


def load_gold_tasks(base_path: Path | None = None) -> list[GoldTask]:
    root = base_path or Path(__file__).resolve().parent.parent.parent / "gold_set"
    tasks: list[GoldTask] = []
    for task_path in sorted(root.glob("task_*.json")):
        payload = json.loads(task_path.read_text(encoding="utf-8"))
        tasks.append(GoldTask.model_validate(payload))
    return tasks


def run_gold_task(task: GoldTask) -> GoldTaskResult:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    state = workflow.create_run(task.question, task.sources)

    actions = [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Default gold-set policy prefers the first conflicting item.",
            },
        )
        for conflict in state.conflicts
    ]
    final_state = workflow.resume_run(state.run_id, actions=actions, approved=True)

    outline_titles = [section.title for section in (final_state.outline.sections if final_state.outline else [])]
    markdown = final_state.final_memo.markdown if final_state.final_memo else ""
    checks = [
        GoldCheckResult(
            name="status_completed",
            passed=final_state.status == "completed",
            detail=f"status={final_state.status}",
        ),
        GoldCheckResult(
            name="min_evidence_items",
            passed=len(final_state.evidence_items) >= task.expected.min_evidence_items,
            detail=f"evidence_items={len(final_state.evidence_items)}",
        ),
        GoldCheckResult(
            name="min_conflict_count",
            passed=len(final_state.conflicts) >= task.expected.min_conflict_count,
            detail=f"conflicts={len(final_state.conflicts)}",
        ),
        GoldCheckResult(
            name="max_conflict_count",
            passed=(
                True
                if task.expected.max_conflict_count is None
                else len(final_state.conflicts) <= task.expected.max_conflict_count
            ),
            detail=f"conflicts={len(final_state.conflicts)}",
        ),
        GoldCheckResult(
            name="required_outline_sections",
            passed=all(section in outline_titles for section in task.expected.required_outline_sections),
            detail=f"outline_titles={outline_titles}",
        ),
        GoldCheckResult(
            name="citation_integrity",
            passed=len(final_state.citation_issues) <= task.expected.citation_integrity.max_issue_count,
            detail=f"citation_issues={len(final_state.citation_issues)}",
        ),
        GoldCheckResult(
            name="required_phrases",
            passed=all(phrase.lower() in markdown.lower() for phrase in task.expected.required_phrases),
            detail="; ".join(task.expected.required_phrases) or "(none)",
        ),
    ]

    return GoldTaskResult(
        task_id=task.task_id,
        all_passed=all(check.passed for check in checks),
        checks=checks,
        summary={
            "status": final_state.status,
            "evidence_items": len(final_state.evidence_items),
            "conflicts": len(final_state.conflicts),
            "citation_issues": len(final_state.citation_issues),
        },
    )


def run_gold_regression(base_path: Path | None = None) -> GoldRegressionResult:
    tasks = load_gold_tasks(base_path=base_path)
    results = [run_gold_task(task) for task in tasks]
    passed_tasks = len([result for result in results if result.all_passed])
    return GoldRegressionResult(
        total_tasks=len(results),
        passed_tasks=passed_tasks,
        results=results,
    )
