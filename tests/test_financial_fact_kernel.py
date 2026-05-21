from __future__ import annotations

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.models import EvidenceItem, RunState, SourceInput, SourceRef
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report, extract_financial_facts
from dossier_agent.services.integrity_gate import build_memo_integrity_gate_report
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def make_item(item_id: str, claim: str) -> EvidenceItem:
    return EvidenceItem(
        id=item_id,
        claim=claim,
        verbatim=claim,
        source=SourceRef(type="text", uri=f"text://{item_id}", title=f"Source {item_id}"),
        sub_question_id="SQ1",
        raw_extraction_id=f"RE{item_id}",
    )


def make_state(items: list[EvidenceItem]) -> RunState:
    return RunState(question="Financial fact test", sources=[SourceInput(type="text", content="placeholder")], evidence_items=items)


def test_financial_fact_kernel_extracts_metric_period_basis_and_value() -> None:
    item = make_item("E1", "Company A GAAP net income grew 12% in FY2025.")

    facts = extract_financial_facts([item])

    assert len(facts) == 1
    fact = facts[0]
    assert fact.metric_family == "net_income"
    assert fact.basis == "gaap"
    assert fact.period_type == "annual"
    assert fact.fiscal_year == 2025
    assert fact.value == 12
    assert fact.unit == "%"
    assert fact.direction == "up"


def test_financial_fact_kernel_warns_on_gaap_and_adjusted_basis_mix() -> None:
    state = make_state(
        [
            make_item("E1", "Company B GAAP net income declined 8% in FY2025."),
            make_item("E2", "Company B adjusted net income grew 14% in FY2025."),
        ]
    )

    report = build_financial_fact_kernel_report(state)

    assert report.issue_count >= 1
    assert any(issue.issue_type == "basis_mismatch" for issue in report.issues)


def test_financial_fact_kernel_flags_same_basis_value_mismatch() -> None:
    state = make_state(
        [
            make_item("E1", "Company C revenue grew 6% in FY2025."),
            make_item("E2", "Company C revenue grew 11% in FY2025."),
        ]
    )

    report = build_financial_fact_kernel_report(state)

    assert report.critical_issues >= 1
    assert any(issue.issue_type == "value_mismatch" for issue in report.issues)


def test_financial_fact_kernel_keeps_quarter_and_annual_separate_warning() -> None:
    state = make_state(
        [
            make_item("E1", "Company D annual revenue grew 4% in FY2025."),
            make_item("E2", "Company D Q4 2025 revenue grew 19%."),
        ]
    )

    report = build_financial_fact_kernel_report(state)

    assert any(issue.issue_type == "period_mismatch" for issue in report.issues)
    assert report.critical_issues == 0


def test_integrity_gate_includes_financial_fact_kernel_failures() -> None:
    state = make_state(
        [
            make_item("E1", "Company E revenue grew 6% in FY2025."),
            make_item("E2", "Company E revenue declined 3% in FY2025."),
        ]
    )

    gate = build_memo_integrity_gate_report(state)

    assert any(check.policy_id == "financial_fact_kernel.consistency" for check in gate.checks)
    financial_check = next(check for check in gate.checks if check.policy_id == "financial_fact_kernel.consistency")
    assert financial_check.status == "fail"


def test_financial_fact_endpoint_returns_kernel_report() -> None:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    client = ApiHarness(app)
    create_resp = client.post(
        "/api/runs",
        json={
            "question": "Check Company F financials",
            "reviewer_id": "reviewer-1",
            "sources": [
                {"type": "text", "label": "10-K", "content": "Company F revenue grew 7% in FY2025."},
                {"type": "text", "label": "Release", "content": "Company F revenue grew 12% in FY2025."},
            ],
        },
        headers={"X-Dossier-Actor": "owner-1"},
    )
    assert create_resp.status_code == 200
    run_id = create_resp.json()["run_id"]
    client.drain_jobs()

    resp = client.get(f"/api/runs/{run_id}/financial-facts")

    assert resp.status_code == 200
    assert resp.json()["fact_count"] >= 2
    assert resp.json()["critical_issues"] >= 1
