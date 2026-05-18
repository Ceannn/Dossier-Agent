from __future__ import annotations

import re
from collections.abc import Callable
from time import perf_counter
from typing import Any

from dossier_agent.models import CitationIssue, EvidenceItem, OutlineSection, RunState, SectionDraft
from dossier_agent.services.llm import LLMClient


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Based on the currently approved evidence, a definitive conclusion is not yet supported."
)
RECOMMENDATION_RISK_KEYWORDS = (
    "risk",
    "pressure",
    "concentration",
    "competitor",
    "crowded",
    "flat",
    "persist",
    "overstates",
    "warning",
    "warned",
)
RISK_SECTION_PRIORITY_KEYWORDS = (
    "concentration",
    "risk",
    "pressure",
    "competitor",
    "crowded",
    "overstates",
    "persist",
    "flat",
)
SECTION_GUIDANCE = {
    "Executive Summary": {
        "writing_goal": "Answer the decision question directly in the opening sentence.",
        "required_moves": [
            "State the current decision stance immediately.",
            "Name the strongest supporting evidence.",
            "Name the main unresolved risk or qualification.",
            "Keep the section concise and board-ready.",
        ],
    },
    "Reported Performance": {
        "writing_goal": "Assess the headline operating and financial performance.",
        "required_moves": [
            "Lead with the clearest supported performance takeaway.",
            "Separate reported performance from interpretation.",
            "Do not drift into broader market risks unless they change the performance reading.",
        ],
    },
    "Quality of Growth and Durability": {
        "writing_goal": "Judge whether momentum appears durable rather than merely headline-deep.",
        "required_moves": [
            "Discuss retention, demand quality, or product momentum.",
            "Explain whether the positive signals look durable.",
        ],
    },
    "Key Risks and Counterpoints": {
        "writing_goal": "Lay out the strongest reasons the current investment case could fail.",
        "required_moves": [
            "Prioritize material risks and counterarguments.",
            "Use resolved conflicts to clarify which claims were rejected and why.",
        ],
    },
    "Recommendation": {
        "writing_goal": "Make a direct recommendation, then state conditions and the key downside risk.",
        "required_moves": [
            "Open with a decision stance rather than a summary.",
            "Explain the primary basis for that stance.",
            "Name the principal condition or risk that would change the recommendation.",
            "Avoid generic hedging in the first sentence.",
        ],
    },
}


def extract_citation_ids(text: str) -> list[str]:
    return [f"E{match}" for match in re.findall(r"\[E(\d+)\]", text)]


def split_paragraphs(markdown: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", markdown) if part.strip()]


def is_non_factual_paragraph(paragraph: str) -> bool:
    stripped = paragraph.strip()
    if not stripped:
        return True
    if stripped.startswith("#"):
        return True
    if stripped in {
        "Evidence insufficient for definitive conclusion.",
        INSUFFICIENT_EVIDENCE_MESSAGE,
    }:
        return True
    return False


def verify_citations(memo: str, approved_items: list[EvidenceItem], all_items: list[EvidenceItem]) -> list[CitationIssue]:
    issues: list[CitationIssue] = []
    approved_ids = {item.id for item in approved_items}
    all_ids = {item.id for item in all_items}

    for citation_id in extract_citation_ids(memo):
        if citation_id not in all_ids:
            issues.append(
                CitationIssue(
                    issue_type="phantom_citation",
                    location=citation_id,
                    detail=f"Citation [{citation_id}] does not exist in evidence items.",
                )
            )
        elif citation_id not in approved_ids:
            issues.append(
                CitationIssue(
                    issue_type="unapproved_citation",
                    location=citation_id,
                    detail=f"Citation [{citation_id}] is not in the approved evidence set.",
                )
            )

    for index, paragraph in enumerate(split_paragraphs(memo), start=1):
        if is_non_factual_paragraph(paragraph):
            continue
        if not re.search(r"\[E\d+\]", paragraph):
            issues.append(
                CitationIssue(
                    issue_type="uncited_paragraph",
                    location=f"Paragraph {index}",
                    detail=f"Paragraph lacks evidence citations: {paragraph[:120]}",
                )
            )
    return issues


def _repair_citation_contract(
    memo: str,
    approved_items: list[EvidenceItem],
    all_items: list[EvidenceItem],
) -> str:
    approved_ids = {item.id for item in approved_items}
    all_ids = {item.id for item in all_items}
    approved_by_id = {item.id: item for item in approved_items}
    repaired: list[str] = []
    for paragraph in split_paragraphs(memo):
        if is_non_factual_paragraph(paragraph):
            repaired.append(paragraph)
            continue
        citation_ids = extract_citation_ids(paragraph)
        if citation_ids:
            valid_ids = [citation_id for citation_id in citation_ids if citation_id in all_ids and citation_id in approved_ids]
            if not valid_ids:
                continue
            repaired.append(paragraph)
            continue
        paragraph_lc = paragraph.lower()
        matched_id = next(
            (
                item.id
                for item in approved_items
                if item.claim.lower() in paragraph_lc or paragraph_lc in item.claim.lower() or paragraph_lc in item.verbatim.lower()
            ),
            None,
        )
        if matched_id and matched_id in approved_by_id:
            repaired.append(f"{paragraph} [{matched_id}]")
        else:
            repaired.append(paragraph)
    return "\n\n".join(repaired).strip() + "\n"


def build_generation_summary(state: RunState) -> str:
    conflict_count = len([conflict for conflict in state.conflicts if conflict.resolution != "unresolved"])
    return (
        f"Decision memo for: {state.question}. "
        f"Use only approved evidence. "
        f"{conflict_count} conflicts have already been resolved by human review."
    )


def _section_heading(title: str) -> str:
    return f"## {title}"


def _pick_recommendation_qualifier(relevant_items: list[EvidenceItem]) -> EvidenceItem | None:
    for item in relevant_items[1:]:
        if any(keyword in item.claim.lower() for keyword in RECOMMENDATION_RISK_KEYWORDS):
            return item
    return relevant_items[1] if len(relevant_items) > 1 else None


def _pick_risk_items(relevant_items: list[EvidenceItem]) -> tuple[EvidenceItem | None, EvidenceItem | None]:
    if not relevant_items:
        return None, None
    primary = next(
        (
            item
            for item in relevant_items
            if any(keyword in item.claim.lower() for keyword in ("concentration", "risk", "warned", "warning"))
        ),
        relevant_items[0],
    )
    secondary = next(
        (
            item
            for item in relevant_items
            if item.id != primary.id
            and any(keyword in item.claim.lower() for keyword in RISK_SECTION_PRIORITY_KEYWORDS)
        ),
        None,
    )
    if secondary is None and len(relevant_items) > 1:
        secondary = next((item for item in relevant_items if item.id != primary.id), None)
    return primary, secondary


def _normalize_section_markdown(title: str, markdown: str) -> str:
    stripped = markdown.strip()
    if not stripped:
        return f"{_section_heading(title)}\n\n{INSUFFICIENT_EVIDENCE_MESSAGE}\n"
    if stripped.startswith("#"):
        return stripped + ("\n" if not stripped.endswith("\n") else "")
    return f"{_section_heading(title)}\n\n{stripped}\n"


def _section_guidance(section: OutlineSection) -> dict[str, Any]:
    return SECTION_GUIDANCE.get(
        section.title,
        {
            "writing_goal": "Write a decision-useful memo section from approved evidence only.",
            "required_moves": [
                "Lead with the strongest supported takeaway.",
                "Name the main qualifier or uncertainty.",
                "End with the decision implication.",
            ],
        },
    )


def _compose_deterministic_section(
    section: OutlineSection,
    relevant_items: list[EvidenceItem],
    resolved_conflicts: list[dict[str, Any]],
) -> str:
    lines = [_section_heading(section.title), ""]
    if not relevant_items:
        lines.append(INSUFFICIENT_EVIDENCE_MESSAGE)
        lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    strongest = relevant_items[0]
    qualifier = _pick_recommendation_qualifier(relevant_items) if section.title.lower() == "recommendation" else (
        relevant_items[1] if len(relevant_items) > 1 else None
    )
    lower_title = section.title.lower()
    if lower_title == "executive summary":
        lines.append(
            "Current approved evidence supports a cautious positive view because "
            f"{strongest.claim.rstrip('.').lower()} [{strongest.id}]"
        )
        if qualifier:
            lines.append("")
            lines.append(
                "The main qualification is that "
                f"{qualifier.claim.rstrip('.').lower()} [{qualifier.id}]"
            )
    elif lower_title == "key risks and counterpoints":
        primary_risk, counterpoint = _pick_risk_items(relevant_items)
        assert primary_risk is not None
        lines.append(
            "The principal risk to this investment case is that "
            f"{primary_risk.claim.rstrip('.').lower()} [{primary_risk.id}]"
        )
        if counterpoint:
            lines.append("")
            lines.append(
                "A second material counterpoint is that "
                f"{counterpoint.claim.rstrip('.').lower()} [{counterpoint.id}]"
            )
        if resolved_conflicts:
            conflict = resolved_conflicts[0]
            kept_items = [item for item in conflict["items"] if item["resolution"] == "keep"]
            discarded_items = [item for item in conflict["items"] if item["resolution"] == "discard"]
            if kept_items and discarded_items and conflict.get("user_rationale"):
                lines.append("")
                lines.append(
                    "Human review rejected the competing revenue interpretation from "
                    f"{discarded_items[0]['id']} and retained {kept_items[0]['id']} because "
                    f"{conflict['user_rationale']} [{kept_items[0]['id']}]"
                )
        lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    elif lower_title == "recommendation":
        lines.append(
            "The currently approved evidence supports a cautious positive recommendation because "
            f"{strongest.claim.rstrip('.').lower()} [{strongest.id}]"
        )
        if qualifier:
            lines.append("")
            lines.append(
                "That view should still be conditioned on the main counterpoint that "
                f"{qualifier.claim.rstrip('.').lower()} [{qualifier.id}]"
            )
    else:
        lines.append(f"{strongest.claim.rstrip('.')} [{strongest.id}]")
        if qualifier:
            lines.append("")
            lines.append(f"{qualifier.claim.rstrip('.')} [{qualifier.id}]")

    if resolved_conflicts:
        conflict = resolved_conflicts[0]
        kept_items = [item for item in conflict["items"] if item["resolution"] == "keep"]
        if kept_items and conflict.get("user_rationale"):
            lines.append("")
            lines.append(
                "Human review resolved this conflict in favor of "
                f"{kept_items[0]['id']} based on: {conflict['user_rationale']} [{kept_items[0]['id']}]"
            )

    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _section_approved_items(section: OutlineSection, approved_items: list[EvidenceItem]) -> list[EvidenceItem]:
    item_map = {item.id: item for item in approved_items}
    return [
        item_map[evidence_id]
        for evidence_id in section.relevant_evidence_ids
        if evidence_id in item_map
    ]


def _section_resolved_conflicts(
    state: RunState,
    section: OutlineSection,
    approved_items: list[EvidenceItem],
) -> list[dict[str, Any]]:
    approved_map = {item.id: item for item in approved_items}
    relevant_ids = set(section.relevant_evidence_ids)
    payload: list[dict[str, Any]] = []
    for conflict in state.conflicts:
        if conflict.resolution == "unresolved":
            continue
        if conflict.item_a_id not in relevant_ids and conflict.item_b_id not in relevant_ids:
            continue
        items = []
        for item_id in (conflict.item_a_id, conflict.item_b_id):
            evidence_item = approved_map.get(item_id)
            discarded = item_id not in approved_map
            claim = evidence_item.claim if evidence_item else next(
                item.claim for item in state.evidence_items if item.id == item_id
            )
            if conflict.resolution == "keep_a":
                resolution = "keep" if item_id == conflict.item_a_id else "discard"
            elif conflict.resolution == "keep_b":
                resolution = "keep" if item_id == conflict.item_b_id else "discard"
            elif conflict.resolution == "delete_both":
                resolution = "discard"
            else:
                resolution = "keep"
            items.append(
                {
                    "id": item_id,
                    "claim": claim,
                    "resolution": resolution if not discarded or resolution == "discard" else "discard",
                }
            )
        payload.append(
            {
                "conflict_id": conflict.id,
                "reason": conflict.reason,
                "items": items,
                "user_rationale": conflict.resolution_rationale or "",
            }
        )
    return payload


def build_section_input(
    state: RunState,
    section: OutlineSection,
    approved_items: list[EvidenceItem],
) -> dict[str, Any]:
    relevant_items = _section_approved_items(section, approved_items)
    relevant_conflicts = _section_resolved_conflicts(state, section, approved_items)
    return {
        "question": state.question,
        "summary": build_generation_summary(state),
        "section": {
            "id": section.id,
            "title": section.title,
            "description": section.description,
            "guidance": _section_guidance(section),
            "approved_evidence": [
                {
                    "id": item.id,
                    "claim": item.claim,
                    "source": item.source.uri
                    + (f" ({item.source.location})" if item.source.location else ""),
                }
                for item in relevant_items
            ],
            "resolved_conflicts": relevant_conflicts,
        },
    }


def generate_section_draft(
    state: RunState,
    section: OutlineSection,
    approved_items: list[EvidenceItem],
    llm: LLMClient,
    trace: Callable[[dict], None] | None = None,
) -> SectionDraft:
    relevant_items = _section_approved_items(section, approved_items)
    resolved_conflicts = _section_resolved_conflicts(state, section, approved_items)
    section_input = build_section_input(state, section, approved_items)
    generation_mode = "deterministic_fallback"

    if relevant_items:
        started = perf_counter()
        try:
            generated = llm.generate_section(section_input)
            markdown = _normalize_section_markdown(section.title, generated)
            generation_mode = "llm"
            if trace is not None:
                trace(
                    {
                        "stage": "generation",
                        "operation": "generate_section",
                        "status": "success",
                        "duration_ms": (perf_counter() - started) * 1000,
                        "detail": f"Generated section {section.id} with provider output.",
                        "metadata": {"section_id": section.id, "section_title": section.title},
                    }
                )
        except Exception:
            markdown = _compose_deterministic_section(section, relevant_items, resolved_conflicts)
            if trace is not None:
                trace(
                    {
                        "stage": "generation",
                        "operation": "generate_section",
                        "status": "fallback",
                        "duration_ms": (perf_counter() - started) * 1000,
                        "detail": f"Provider generation failed for section {section.id}; deterministic fallback used.",
                        "fallback_used": True,
                        "metadata": {"section_id": section.id, "section_title": section.title},
                    }
                )
    else:
        markdown = _compose_deterministic_section(section, relevant_items, resolved_conflicts)
        if trace is not None:
            trace(
                {
                    "stage": "generation",
                    "operation": "generate_section",
                    "status": "skipped",
                    "detail": f"Skipped provider generation for section {section.id}; no approved evidence mapped.",
                    "metadata": {"section_id": section.id, "section_title": section.title},
                }
            )

    issues = verify_citations(markdown, relevant_items, state.evidence_items)
    if issues:
        markdown = _compose_deterministic_section(section, relevant_items, resolved_conflicts)
        issues = verify_citations(markdown, relevant_items, state.evidence_items)
        generation_mode = "deterministic_fallback"
        if trace is not None:
            trace(
                {
                    "stage": "generation",
                    "operation": "generate_section",
                    "status": "fallback",
                    "detail": f"Section {section.id} violated citation contract; deterministic fallback reapplied.",
                    "fallback_used": True,
                    "metadata": {"section_id": section.id, "issue_count": len(issues)},
                }
            )

    return SectionDraft(
        section_id=section.id,
        title=section.title,
        markdown=markdown,
        approved_evidence_ids=[item.id for item in relevant_items],
        resolved_conflict_ids=[conflict["conflict_id"] for conflict in resolved_conflicts],
        generation_mode=generation_mode,
        support_summary=(
            f"Uses {len(relevant_items)} approved evidence item(s) and "
            f"{len(resolved_conflicts)} resolved conflict(s)."
        ),
        citation_issues=issues,
    )


def assemble_memo_from_sections(state: RunState) -> str:
    lines = [f"# Decision Memo: {state.question}", ""]
    draft_map = {draft.section_id: draft for draft in state.section_drafts}
    ordered_drafts = (
        [draft_map[section.id] for section in state.outline.sections if section.id in draft_map]
        if state.outline
        else state.section_drafts
    )
    for draft in ordered_drafts:
        lines.append(draft.markdown.strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def finalize_memo_markdown(
    state: RunState,
    llm: LLMClient,
    trace: Callable[[dict], None] | None = None,
) -> tuple[str, list[CitationIssue]]:
    approved_items = [item for item in state.evidence_items if item.id in state.approved_evidence_ids]
    memo = assemble_memo_from_sections(state)
    issues = verify_citations(memo, approved_items, state.evidence_items)
    if issues:
        started = perf_counter()
        try:
            repaired = llm.repair_memo(
                state.question,
                memo,
                approved_items,
                [issue.model_dump(mode="json") for issue in issues],
            )
            if trace is not None:
                trace(
                    {
                        "stage": "export",
                        "operation": "repair_memo",
                        "status": "success",
                        "duration_ms": (perf_counter() - started) * 1000,
                        "detail": f"Repair step ran against {len(issues)} citation issue(s).",
                        "metadata": {"issue_count": len(issues)},
                    }
                )
        except Exception:
            repaired = memo
            if trace is not None:
                trace(
                    {
                        "stage": "export",
                        "operation": "repair_memo",
                        "status": "fallback",
                        "duration_ms": (perf_counter() - started) * 1000,
                        "detail": "Repair step failed; original memo retained.",
                        "fallback_used": True,
                        "metadata": {"issue_count": len(issues)},
                    }
                )
        repaired_issues = verify_citations(repaired, approved_items, state.evidence_items)
        if len(repaired_issues) <= len(issues):
            memo = repaired
            issues = repaired_issues
    if issues:
        memo = assemble_memo_from_sections(state)
        issues = verify_citations(memo, approved_items, state.evidence_items)
    if issues:
        original_issue_count = len(issues)
        repaired = _repair_citation_contract(memo, approved_items, state.evidence_items)
        repaired_issues = verify_citations(repaired, approved_items, state.evidence_items)
        if len(repaired_issues) < len(issues):
            memo = repaired
            issues = repaired_issues
            if trace is not None:
                trace(
                    {
                        "stage": "export",
                        "operation": "repair_memo",
                        "status": "fallback",
                        "detail": "Local citation repair improved the final memo citation contract.",
                        "fallback_used": True,
                        "metadata": {
                            "original_issue_count": original_issue_count,
                            "repaired_issue_count": len(repaired_issues),
                        },
                    }
                )
    return memo, issues
