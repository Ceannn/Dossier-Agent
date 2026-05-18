from dossier_agent.models import CitationIssue, EvidenceItem, SourceRef
from dossier_agent.services.memo import _repair_citation_contract, verify_citations


def make_item(item_id: str) -> EvidenceItem:
    return EvidenceItem(
        id=item_id,
        claim=f"Claim for {item_id}",
        verbatim=f"Verbatim for {item_id}",
        source=SourceRef(type="text", uri="text://source-1", title="Source 1", location="Paragraph 1"),
        sub_question_id="SQ1",
        raw_extraction_id="RE1",
    )


def test_verify_citations_detects_all_p0_issues() -> None:
    approved = [make_item("E1")]
    all_items = [make_item("E1"), make_item("E2")]
    memo = (
        "# Decision Memo\n\n"
        "This paragraph cites a missing item. [E9]\n\n"
        "This paragraph cites an unapproved item. [E2]\n\n"
        "This paragraph has no citation."
    )

    issues = verify_citations(memo, approved, all_items)
    issue_types = [issue.issue_type for issue in issues]

    assert "phantom_citation" in issue_types
    assert "unapproved_citation" in issue_types
    assert "uncited_paragraph" in issue_types


def test_local_citation_repair_drops_invalid_cited_paragraphs_and_keeps_supported_claims() -> None:
    approved = [make_item("E1")]
    all_items = [make_item("E1"), make_item("E2")]
    memo = (
        "# Decision Memo\n\n"
        "Claim for E1 [E1]\n\n"
        "This paragraph cites a hallucinated item. [E99]\n\n"
        "This paragraph cites an unapproved item. [E2]"
    )

    repaired = _repair_citation_contract(memo, approved, all_items)

    assert "Claim for E1 [E1]" in repaired
    assert "E99" not in repaired
    assert "[E2]" not in repaired
    assert verify_citations(repaired, approved, all_items) == []
