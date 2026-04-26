from __future__ import annotations

from difflib import unified_diff

from dossier_agent.models import ArtifactVersion, SectionCompare
from dossier_agent.services.memo import extract_citation_ids


def compare_artifact_versions(
    current: ArtifactVersion,
    previous: ArtifactVersion,
) -> dict[str, object]:
    section_ids = sorted(set(current.section_markdown) | set(previous.section_markdown))
    changed_sections: list[SectionCompare] = []

    for section_id in section_ids:
        current_markdown = current.section_markdown.get(section_id, "")
        previous_markdown = previous.section_markdown.get(section_id, "")
        current_citations = sorted(set(extract_citation_ids(current_markdown)))
        previous_citations = sorted(set(extract_citation_ids(previous_markdown)))
        diff_lines = list(
            unified_diff(
                previous_markdown.splitlines(),
                current_markdown.splitlines(),
                fromfile=f"{section_id}:previous",
                tofile=f"{section_id}:current",
                lineterm="",
            )
        )
        changed_sections.append(
            SectionCompare(
                section_id=section_id,
                title=_extract_section_title(current_markdown or previous_markdown, fallback=section_id),
                status="changed" if current_markdown != previous_markdown else "unchanged",
                added_citations=sorted(set(current_citations) - set(previous_citations)),
                removed_citations=sorted(set(previous_citations) - set(current_citations)),
                line_diff="\n".join(diff_lines[:40]),
            )
        )

    changed_only = [section for section in changed_sections if section.status == "changed"]
    return {
        "current_version_id": current.version_id,
        "previous_version_id": previous.version_id,
        "changed_section_count": len(changed_only),
        "changed_sections": changed_only,
        "citation_diff": {
            "added": sorted(set(current.citation_ids) - set(previous.citation_ids)),
            "removed": sorted(set(previous.citation_ids) - set(current.citation_ids)),
        },
    }


def _extract_section_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            return stripped[3:]
    return fallback
