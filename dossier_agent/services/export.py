from __future__ import annotations

from dossier_agent.models import ArtifactVersion, MemoArtifact, RunState
from dossier_agent.services.memo import extract_citation_ids


def build_provenance_map(state: RunState) -> dict[str, list[str]]:
    cited_ids = set(extract_citation_ids(state.memo_draft))
    provenance: dict[str, list[str]] = {}
    if not state.outline:
        return provenance
    for section in state.outline.sections:
        provenance[section.id] = [evidence_id for evidence_id in section.relevant_evidence_ids if evidence_id in cited_ids]
    return provenance


def build_section_markdown_map(state: RunState) -> dict[str, str]:
    return {
        draft.section_id: draft.markdown
        for draft in state.section_drafts
    }


def render_evidence_appendix(state: RunState) -> str:
    cited_ids = set(extract_citation_ids(state.memo_draft))
    lines: list[str] = []
    for item in state.evidence_items:
        if item.id not in cited_ids:
            continue
        lines.append(f"### [{item.id}]")
        lines.append(f"Claim: {item.claim}")
        lines.append(f"Verbatim: {item.verbatim}")
        source_line = item.source.uri
        if item.source.location:
            source_line = f"{source_line} ({item.source.location})"
        lines.append(f"Source: {source_line}")
        lines.append("")
    return "\n".join(lines).strip()


def build_artifact(state: RunState) -> MemoArtifact:
    appendix = render_evidence_appendix(state)
    provenance_map = build_provenance_map(state)
    citation_check = {
        "issue_count": len(state.citation_issues),
        "issues": [issue.model_dump(mode="json") for issue in state.citation_issues],
        "approved_evidence_count": len(state.approved_evidence_ids),
        "cited_evidence_count": len(set(extract_citation_ids(state.memo_draft))),
    }
    markdown = state.memo_draft.strip()
    markdown += "\n\n---\n\n## Evidence Appendix\n\n"
    markdown += appendix or "No approved evidence was cited."
    markdown += "\n\n---\n\n## Citation Integrity Report\n\n"
    if state.citation_issues:
        for issue in state.citation_issues:
            markdown += f"- {issue.issue_type}: {issue.location} - {issue.detail}\n"
    else:
        markdown += "- No citation issues detected.\n"
    return MemoArtifact(
        run_id=state.run_id,
        markdown=markdown,
        evidence_appendix=[item for item in state.evidence_items if item.id in set(extract_citation_ids(state.memo_draft))],
        provenance_map=provenance_map,
        citation_check_result=citation_check,
    )


def build_artifact_version(
    state: RunState,
    source: str = "initial_generation",
    regenerated_section_id: str | None = None,
) -> ArtifactVersion:
    return ArtifactVersion(
        run_id=state.run_id,
        markdown=state.final_memo.markdown if state.final_memo else "",
        section_markdown=build_section_markdown_map(state),
        citation_ids=sorted(set(extract_citation_ids(state.memo_draft))),
        source=source,
        regenerated_section_id=regenerated_section_id,
    )
