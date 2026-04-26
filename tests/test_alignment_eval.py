from dossier_agent.models import EvidenceItem, SourceRef
from dossier_agent.services.eval import (
    eval_claim_evidence_alignment,
    eval_source_reliability,
    eval_temporal_consistency,
    extract_claim_citation_pairs,
)
from dossier_agent.services.support import build_claim_support_matrix

from tests.fakes import FakeLLMClient


def make_item(item_id: str, claim: str) -> EvidenceItem:
    return EvidenceItem(
        id=item_id,
        claim=claim,
        verbatim=claim,
        source=SourceRef(type="text", uri="text://source-1", title="Source 1", location="Paragraph 1"),
        sub_question_id="SQ1",
        raw_extraction_id="RE1",
    )


def test_extract_claim_citation_pairs_splits_per_citation() -> None:
    memo = (
        "# Decision Memo\n\n"
        "Revenue grew 15% in 2024. [E1][E2]\n\n"
        "Competition remains intense. [E3]"
    )

    pairs = extract_claim_citation_pairs(memo)

    assert pairs == [
        ("Revenue grew 15% in 2024.", "E1"),
        ("Revenue grew 15% in 2024.", "E2"),
        ("Competition remains intense.", "E3"),
    ]


def test_eval_claim_evidence_alignment_counts_labels() -> None:
    memo = (
        "# Decision Memo\n\n"
        "Revenue grew 15% in 2024. [E1]\n\n"
        "The business is dominant in every segment. [E2]"
    )
    evidence_items = [
        make_item("E1", "Revenue grew 15% in 2024."),
        make_item("E2", "Competition remains intense in the core market."),
    ]

    result = eval_claim_evidence_alignment(memo, evidence_items, FakeLLMClient())

    assert result.total_checked == 2
    assert result.fully_supported == 1
    assert result.not_supported == 1
    assert result.full_support_rate == 0.5


def test_eval_source_reliability_classifies_common_source_types() -> None:
    evidence_items = [
        make_item("E1", "Revenue grew 15% in 2024.").model_copy(
            update={"source": SourceRef(type="text", uri="text://source-1", title="Management Update")}
        ),
        make_item("E2", "Demand was mixed.").model_copy(
            update={"source": SourceRef(type="pdf", uri="/tmp/analyst_note.pdf", title="Analyst Note")}
        ),
        make_item("E3", "Competition is intense.").model_copy(
            update={"source": SourceRef(type="url", uri="https://example.com/blog/post", title="Market Commentary")}
        ),
    ]

    result = eval_source_reliability(evidence_items)

    labels = {detail.source_uri: detail.reliability_label for detail in result.details}
    assert result.total_sources == 3
    assert labels["text://source-1"] == "primary"
    assert labels["/tmp/analyst_note.pdf"] == "secondary"
    assert labels["https://example.com/blog/post"] in {"commentary", "unknown"}


def test_eval_temporal_consistency_flags_future_and_stale_claims() -> None:
    evidence_items = [
        make_item("E1", "Revenue grew 15% in 2020."),
        make_item("E2", "Margin improvement may not persist into 2025."),
    ]

    result = eval_temporal_consistency(evidence_items)

    assert result.total_checked == 2
    assert result.future_looking_count == 1
    assert result.stale_risk_count >= 1
    assert result.mixed_temporal_signals is True


def test_build_claim_support_matrix_scores_cited_claims() -> None:
    evidence_items = [
        make_item("E1", "Revenue grew 15% in 2024."),
        make_item("E2", "Revenue grew 15% in 2024 and margin expanded.").model_copy(
            update={"source": SourceRef(type="text", uri="text://source-2", title="Source 2")}
        ),
    ]
    memo = "Revenue grew 15% in 2024 and margin improved. [E1] [E2]"

    matrix = build_claim_support_matrix("run-1", memo, evidence_items)

    assert matrix.total_claims == 1
    assert matrix.avg_support_score > 0.5
    assert matrix.rows[0].support_label in {"partial", "strong"}
    assert matrix.rows[0].source_count == 2
