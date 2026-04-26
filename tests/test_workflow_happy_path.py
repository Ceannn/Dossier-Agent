import json
from pathlib import Path

from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.workflow import WorkflowService

from tests.fakes import FakeLLMClient


def load_demo_sources() -> tuple[str, list[SourceInput]]:
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(source) for source in payload["sources"]]


def test_happy_path_generates_memo_after_review() -> None:
    question, sources = load_demo_sources()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())

    state = workflow.create_run(question, sources)

    assert state.status == "awaiting_review"
    assert state.evidence_items
    assert len(state.conflicts) == 1
    assert [section.title for section in state.outline.sections] == [
        "Executive Summary",
        "Reported Performance",
        "Quality of Growth and Durability",
        "Key Risks and Counterpoints",
        "Recommendation",
    ]
    assert state.outline.sections[-1].relevant_evidence_ids[:3] == ["E1", "E2", "E6"]

    resumed = workflow.resume_run(
        state.run_id,
        actions=[
            ReviewAction(
                action_type="resolve_conflict",
                target_id=conflict.id,
                detail={
                    "resolution": "keep_a",
                    "user_rationale": "Prefer the issuer-reported metric for this test.",
                },
            )
            for conflict in state.conflicts
        ],
        approved=True,
    )

    assert resumed.status == "completed"
    assert resumed.final_memo is not None
    assert resumed.final_memo.markdown
    assert resumed.section_drafts
    assert len(resumed.section_drafts) == len(resumed.outline.sections)
    assert resumed.generation_progress.phase == "completed"
    assert resumed.conflicts[0].resolution_rationale == "Prefer the issuer-reported metric for this test."
    assert "current approved evidence supports a cautious positive view" in resumed.final_memo.markdown.lower()
    assert "principal risk to this investment case" in resumed.final_memo.markdown.lower()
    assert "cautious positive recommendation" in resumed.final_memo.markdown.lower()
    assert "Evidence Appendix" in resumed.final_memo.markdown
