from dossier_agent.models import ConflictPair, EvidenceItem, MemoOutline, OutlineSection, RunState, SourceInput, SourceRef, SubQuestion
from dossier_agent.services.evidence_graph import build_evidence_graph
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.guardrails import build_policy_check_report


def test_evidence_graph_gap_and_policy_reports_are_structured() -> None:
    item = EvidenceItem(
        id="E1",
        claim="Revenue grew 15% in 2024.",
        verbatim="Revenue grew 15% in 2024.",
        source=SourceRef(type="text", uri="text://source-1", title="Management Update"),
        sub_question_id="SQ1",
        raw_extraction_id="RE1",
    )
    state = RunState(
        question="Should we invest?",
        sources=[SourceInput(type="text", content="Revenue grew 15% in 2024 and risks remain.", label="Management Update")],
        research_plan=[SubQuestion(id="SQ1", question="What changed?", rationale="Find core facts.")],
        evidence_items=[item],
        conflicts=[ConflictPair(id="CP1", item_a_id="E1", item_b_id="E2", reason="Conflicting revenue claims.")],
        outline=MemoOutline(
            sections=[
                OutlineSection(
                    id="SEC1",
                    title="Executive Summary",
                    description="Summarize the decision.",
                    relevant_evidence_ids=["E1"],
                    order=1,
                )
            ]
        ),
        status="awaiting_review",
        current_step="awaiting_review",
    )

    graph = build_evidence_graph(state)
    gaps = build_evidence_gap_report(state)
    policy = build_policy_check_report(state)

    assert graph.summary["evidence"] == 1
    assert graph.summary["conflict"] == 1
    assert gaps.total_gaps >= 1
    assert policy.overall_status == "fail"
    assert any(check.policy_id == "review.conflicts_resolved" for check in policy.checks)
