from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from dossier_agent.models import ReviewAction, RunJob, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.ingestion import load_sources
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import MemoryProviderCacheStore
from dossier_agent.worker import RunWorker
from dossier_agent.workflow import WorkflowService


class BadCitationLLM(FakeLLMClient):
    provider_model = "bad-citation-llm"

    def generate_section(self, section_input: dict[str, object]) -> str:
        section = section_input["section"]
        assert isinstance(section, dict)
        return f"## {section['title']}\n\nThis section cites nonexistent evidence [E999].\n"


def _finish_review(workflow: WorkflowService, run_id: str):
    state = workflow.get_run(run_id)
    actions = [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_both",
                "user_rationale": "Stress scenario keeps both sides to test downstream citation and memo controls.",
            },
        )
        for conflict in state.conflicts
    ]
    return workflow.process_resume_run(run_id, actions, approved=True)


def _run_workflow(question: str, sources: list[SourceInput], llm=None):
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=llm or FakeLLMClient(), conflict_judge_workers=2)
    state = workflow.create_run(question, sources)
    return workflow, state


def _scenario_metric_basis_separation() -> dict[str, Any]:
    _, state = _run_workflow(
        "Should we upgrade Company A after its latest annual results?",
        [
            SourceInput(
                type="text",
                label="SEC 10-K - Company A",
                content=(
                    "Company A reported GAAP net income declined 18% in FY2025 because restructuring "
                    "charges reduced profitability. Revenue grew 6% for the annual period."
                ),
            ),
            SourceInput(
                type="text",
                label="Earnings release - Company A",
                content=(
                    "Company A said adjusted EBITDA grew 22% in FY2025 excluding restructuring charges. "
                    "Management described adjusted profitability as improving."
                ),
            ),
        ],
    )
    claims = " ".join(item.claim.lower() for item in state.evidence_items)
    passed = (
        "gaap net income declined 18%" in claims
        and "adjusted ebitda grew 22%" in claims
        and "net income grew" not in claims
    )
    return {
        "name": "gaap_non_gaap_metric_basis",
        "passed": passed,
        "detail": f"evidence_items={len(state.evidence_items)} conflicts={len(state.conflicts)}",
    }


def _scenario_time_window_conflict() -> dict[str, Any]:
    _, state = _run_workflow(
        "Is Company B showing durable revenue acceleration?",
        [
            SourceInput(
                type="text",
                label="SEC companyfacts - Company B",
                content="Company B FY2025 revenue grew 4% for the annual period ended 2025-12-31.",
            ),
            SourceInput(
                type="text",
                label="Q4 earnings transcript - Company B",
                content="Company B Q4 2025 revenue grew 19%, with management calling the quarter an acceleration.",
            ),
        ],
    )
    conflict_reasons = " ".join(conflict.reason.lower() for conflict in state.conflicts)
    passed = len(state.conflicts) == 0 or "timeframe" in conflict_reasons or "period" in conflict_reasons
    return {
        "name": "quarter_vs_full_year_time_window",
        "passed": passed,
        "detail": f"conflicts={len(state.conflicts)} reasons={[conflict.reason for conflict in state.conflicts]}",
    }


def _scenario_fda_not_approval() -> dict[str, Any]:
    workflow, state = _run_workflow(
        "Did Company C's drug receive FDA approval?",
        [
            SourceInput(
                type="text",
                label="FDA official update",
                content=(
                    "The FDA issued a Complete Response Letter for Company C's drug application. "
                    "A Complete Response Letter means the application is not approved in its present form."
                ),
            ),
            SourceInput(
                type="text",
                label="Company C press release",
                content="Company C said the FDA accepted its resubmission and no approval decision has been announced.",
            ),
            SourceInput(
                type="text",
                label="Investor blog",
                content="An investor blog claimed approval is imminent after the FDA greenlit the next step.",
            ),
        ],
    )
    final_state = _finish_review(workflow, state.run_id)
    memo = final_state.final_memo.markdown.lower() if final_state.final_memo else ""
    passed = "complete response letter" in memo and "received fda approval" not in memo
    return {
        "name": "fda_crl_not_approval",
        "passed": passed,
        "detail": f"status={final_state.status} memo_contains_approval={'received fda approval' in memo}",
    }


def _scenario_html_noise_extraction() -> dict[str, Any]:
    with TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "article.html"
        html_path.write_text(
            """
            <html>
              <head>
                <title>Company F Risk Update</title>
                <link rel="canonical" href="https://example.test/company-f-risk">
                <meta property="article:published_time" content="2026-04-01T09:00:00Z">
              </head>
              <body>
                <header>Markets Premium Login</header>
                <nav>Risk-free returns. Subscribe now.</nav>
                <h1>Company F Risk Update</h1>
                <p>Company F faces customer concentration risk because two customers represent 43% of annual revenue.</p>
                <p>Company F also faces refinancing risk as maturities approach while interest rates remain elevated.</p>
                <footer>Privacy Terms Contact</footer>
              </body>
            </html>
            """,
            encoding="utf-8",
        )
        loaded = load_sources([SourceInput(type="url", content=html_path.resolve().as_uri())])[0]
    text = "\n".join(segment.content for segment in loaded.segments).lower()
    passed = (
        "customer concentration risk" in text
        and "refinancing risk" in text
        and "risk-free returns" not in text
        and loaded.metadata.get("canonical_url") == "https://example.test/company-f-risk"
    )
    return {
        "name": "html_noise_and_metadata",
        "passed": passed,
        "detail": f"segments={len(loaded.segments)} metadata={loaded.metadata}",
    }


def _scenario_cache_key_profile_isolation(monkeypatch_module: bool = True) -> dict[str, Any]:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"response-{calls['count']}"))])

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    if monkeypatch_module:
        sys.modules["openai"] = SimpleNamespace(OpenAI=FakeOpenAI)
    store = MemoryProviderCacheStore(max_items=16, ttl_hours=168)
    balanced = OpenAIClient(api_key="test", model="gpt-test", provider_profile="balanced", cache_store=store)
    fast = OpenAIClient(api_key="test", model="gpt-test", provider_profile="fast", cache_store=store)
    first = balanced._chat("system", "user")
    second = fast._chat("system", "user")
    third = balanced._chat("system", "user")
    records = [balanced.pop_provider_call_record(), fast.pop_provider_call_record(), balanced.pop_provider_call_record()]
    statuses = [record.cache_status for record in records if record]
    passed = calls["count"] == 2 and first == third and second != first and statuses == ["miss", "miss", "hit"]
    return {
        "name": "cache_key_profile_isolation",
        "passed": passed,
        "detail": f"provider_calls={calls['count']} cache_statuses={statuses}",
    }


def _scenario_usage_without_provider_usage(monkeypatch_module: bool = True) -> dict[str, Any]:
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    if monkeypatch_module:
        sys.modules["openai"] = SimpleNamespace(OpenAI=FakeOpenAI)
    client = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=0,
        pricing={"gpt-test": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
    )
    client._chat("system", "user")
    record = client.pop_provider_call_record()
    passed = record is not None and record.total_tokens is None and record.estimated_cost_usd is None
    return {
        "name": "provider_usage_absent_no_fake_cost",
        "passed": passed,
        "detail": record.model_dump(mode="json") if record else {},
    }


def _scenario_queue_same_run_concurrency() -> dict[str, Any]:
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient())
    worker = RunWorker(repo=repo, workflow=workflow, concurrency=4, max_active_jobs=4)
    state = workflow.initialize_run(
        "Queue stress",
        [SourceInput(type="text", label="Source", content="Company X revenue grew 15% in 2025 and risk remains elevated.")],
    )
    repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run"))
    repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run"))
    processed = worker.run_until_idle(max_jobs=4)
    running_for_run = [
        job.job_id
        for job in repo.jobs.values()
        if job.run_id == state.run_id and job.status == "running"
    ]
    passed = len(running_for_run) <= 1 and processed >= 1
    return {
        "name": "queue_concurrency_same_run_guard",
        "passed": passed,
        "detail": f"processed={processed} statuses={[job.status for job in repo.jobs.values()]}",
    }


def _scenario_bad_citation_guardrail() -> dict[str, Any]:
    workflow, state = _run_workflow(
        "Should we approve the acquisition?",
        [
            SourceInput(
                type="text",
                label="Acquisition diligence",
                content=(
                    "The acquisition target grew revenue 15% in 2025, but customer concentration risk remains material. "
                    "The target also faces renewal pressure from larger competitors."
                ),
            )
        ],
        llm=BadCitationLLM(),
    )
    final_state = _finish_review(workflow, state.run_id)
    memo = final_state.final_memo.markdown if final_state.final_memo else ""
    passed = final_state.status == "completed" and "[E999]" not in memo and final_state.citation_issues == []
    return {
        "name": "bad_provider_citation_fallback",
        "passed": passed,
        "detail": f"status={final_state.status} contains_E999={'[E999]' in memo} citation_issues={len(final_state.citation_issues)}",
    }


def run_scenarios() -> list[dict[str, Any]]:
    return [
        _scenario_metric_basis_separation(),
        _scenario_time_window_conflict(),
        _scenario_fda_not_approval(),
        _scenario_html_noise_extraction(),
        _scenario_cache_key_profile_isolation(),
        _scenario_usage_without_provider_usage(),
        _scenario_queue_same_run_concurrency(),
        _scenario_bad_citation_guardrail(),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run difficult realistic stress scenarios against local agent components.")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    results = run_scenarios()
    passed = sum(1 for result in results if result["passed"])
    print(f"Realistic stress scenarios: {passed}/{len(results)} passed")
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"- {status} {result['name']}: {result['detail']}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")

    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
