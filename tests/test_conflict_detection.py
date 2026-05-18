import json
import time
from pathlib import Path

from dossier_agent.models import EvidenceItem, SourceInput, SourceRef
from dossier_agent.services.conflicts import conflict_feature_summary, detect_conflicts
from dossier_agent.services.evidence import structure_evidence
from dossier_agent.services.ingestion import gather_extractions, load_sources

from tests.fakes import FakeLLMClient


def load_demo_sources() -> list[SourceInput]:
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    return [SourceInput.model_validate(source) for source in payload["sources"]]


def test_conflict_detection_restricts_to_same_metric_family() -> None:
    llm = FakeLLMClient()
    subquestions = llm.plan("Should we invest in Company X?", "demo")
    raw_extractions = gather_extractions(load_sources(load_demo_sources()), subquestions)
    evidence_items = structure_evidence(raw_extractions, llm)

    conflicts = detect_conflicts(evidence_items, llm)

    assert len(conflicts) == 1
    assert conflicts[0].item_a_id == "E1"
    assert conflicts[0].item_b_id == "E4"


def make_item(item_id: str, claim: str, sub_question_id: str = "SQ1") -> EvidenceItem:
    return EvidenceItem(
        id=item_id,
        claim=claim,
        verbatim=claim,
        source=SourceRef(type="text", uri="text://source-1", title="Source 1", location="Paragraph 1"),
        sub_question_id=sub_question_id,
        raw_extraction_id=f"RE{item_id[1:]}",
    )


def test_conflict_detection_does_not_flag_same_metric_across_different_years() -> None:
    items = [
        make_item("E1", "Revenue grew 15% in 2024 after strong renewals."),
        make_item("E2", "Revenue declined 10% in 2025 as demand softened."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_does_not_flag_quarter_against_full_year() -> None:
    items = [
        make_item("E1", "Company B FY2025 revenue grew 4% for the annual period ended 2025-12-31."),
        make_item("E2", "Company B Q4 2025 revenue grew 19%, with management calling the quarter an acceleration."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_does_not_flag_different_metrics_with_shared_numbers() -> None:
    items = [
        make_item("E1", "Revenue grew 15% in 2024 to $460 million."),
        make_item("E2", "Two customers represented 41% of annual revenue in 2024."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_does_not_treat_growth_word_as_revenue_metric() -> None:
    items = [
        make_item("E1", "NVIDIA revenue for the annual period ended 2026-01-25 was $130.497 billion; revenue grew 114.2% versus the prior annual period."),
        make_item("E2", "NVIDIA net income for the annual period ended 2026-01-25 was $72.880 billion; net income grew 145.3% versus the prior annual period."),
        make_item("E3", "NVIDIA operating income for the annual period ended 2026-01-25 was $81.453 billion; operating income grew 147.2% versus the prior annual period."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_ignores_years_and_form_numbers_in_risk_paragraphs() -> None:
    items = [
        make_item("E1", "PFIZER revenue for the annual period ended 2025-12-31 was $62.579 billion, compared with $63.627 billion for 2024-12-31; revenue decreased 1.6% versus the prior annual period."),
        make_item("E2", "Risk factor excerpt 3: 2025 Form 10-K discusses risks related to COVID-19 products and the ability to accurately predict revenue forecasts."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_flags_margin_mismatch_on_same_period() -> None:
    items = [
        make_item("E1", "Operating margin improved to 18% in 2024."),
        make_item("E2", "Operating margin was 12% in 2024."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert len(conflicts) == 1
    assert conflicts[0].reason == "Claims use different quantitative values for the same topic."


def test_conflict_detection_compares_same_metric_across_subquestions() -> None:
    items = [
        make_item("E1", "Management said gross retention was 96% in 2024.", sub_question_id="SQ1"),
        make_item("E2", "The customer audit says gross retention was 88% in 2024.", sub_question_id="SQ2"),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert len(conflicts) == 1
    assert conflicts[0].item_a_id == "E1"
    assert conflicts[0].item_b_id == "E2"


def test_conflict_detection_does_not_treat_customer_audit_as_concentration_metric() -> None:
    items = [
        make_item("E1", "The customer audit says gross retention was 88% in 2024.", sub_question_id="SQ1"),
        make_item("E2", "Two customers represented 39% of annual revenue in 2024.", sub_question_id="SQ2"),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


def test_conflict_detection_ignores_news_item_ordinals() -> None:
    items = [
        make_item("E1", "News item 1: Nvidia stock closes at record, pushing market cap past $5 trillion."),
        make_item("E2", "News item 2: Nvidia stock clinches record close, pushing market cap over $5 trillion once again."),
    ]

    conflicts = detect_conflicts(items, FakeLLMClient())

    assert conflicts == []


class SlowJudgeLLM(FakeLLMClient):
    def judge_conflict(self, claim_a: str, claim_b: str, source_a: str, source_b: str) -> dict[str, object]:
        if "first" in claim_a.lower() or "first" in claim_b.lower():
            time.sleep(0.03)
        return {"is_conflicting": True, "reason": f"judge:{claim_a[:5]}:{claim_b[:5]}"}


def test_conflict_detection_parallel_judge_preserves_pair_order() -> None:
    items = [
        make_item("E1", "Operating margin first topic requires review in 2024."),
        make_item("E2", "Operating margin second topic requires review in 2024."),
        make_item("E3", "Operating margin third topic requires review in 2024."),
    ]

    conflicts = detect_conflicts(items, SlowJudgeLLM(), judge_workers=3)

    assert [(conflict.item_a_id, conflict.item_b_id) for conflict in conflicts] == [
        ("E1", "E2"),
        ("E1", "E3"),
        ("E2", "E3"),
    ]


def test_structure_evidence_keeps_concentration_and_renewal_quality_claims() -> None:
    llm = FakeLLMClient()
    raw_extractions = gather_extractions(
        load_sources(
            [
                SourceInput(
                    type="text",
                    label="Risk Pack",
                    content=(
                        "The customer audit says Company R gross retention was 88% in 2024 after excluding two one-time "
                        "contract extensions. It also says renewal quality weakened in the second half. A risk note says "
                        "customer concentration remains the key diligence issue before approval."
                    ),
                )
            ]
        ),
        llm.plan("Should we invest?", "demo"),
    )

    evidence_items = structure_evidence(raw_extractions, llm)
    claims = " ".join(item.claim for item in evidence_items).lower()

    assert "renewal quality weakened" in claims
    assert "customer concentration remains" in claims


def test_conflict_feature_summary_reports_timeframe_separation() -> None:
    item_a = make_item("E1", "Revenue grew 15% in 2024 after strong renewals.")
    item_b = make_item("E2", "Revenue declined 10% in 2025 as demand softened.")

    summary = conflict_feature_summary(item_a, item_b)

    assert summary["same_timeframe"] is False
    assert "revenue" in summary["metric_family"]
