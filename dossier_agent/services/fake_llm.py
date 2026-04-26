from __future__ import annotations

import re

from dossier_agent.models import AlignmentCheck, EvidenceItem, SubQuestion
from dossier_agent.services.llm import LLMClient
from dossier_agent.services.memo import INSUFFICIENT_EVIDENCE_MESSAGE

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


class FakeLLMClient(LLMClient):
    """Deterministic local fallback for cheap development and repeatable tests."""

    provider_mode = "fake"
    provider_model = "fake-llm"
    provider_profile = "deterministic"

    def plan(self, question: str, sources_summary: str) -> list[SubQuestion]:
        return [
            SubQuestion(
                id="SQ1",
                question="What do the provided sources claim about Company X performance in 2024?",
                rationale="Capture the core factual record.",
            ),
            SubQuestion(
                id="SQ2",
                question="What risks, caveats, or conflicting views appear in the provided sources?",
                rationale="Surface uncertainty and disagreement before generation.",
            ),
        ]

    def structure_extraction(self, extraction_text: str, sub_question_id: str) -> list[dict[str, str]]:
        return []

    def judge_conflict(self, claim_a: str, claim_b: str, source_a: str, source_b: str) -> dict[str, object]:
        a = claim_a.lower()
        b = claim_b.lower()
        if "revenue grew 15%" in a and "remained essentially flat" in b:
            return {"is_conflicting": True, "reason": "One claim says revenue grew 15%, the other says it was flat."}
        if "remained essentially flat" in a and "revenue grew 15%" in b:
            return {"is_conflicting": True, "reason": "One claim says revenue was flat, the other says it grew 15%."}
        return {"is_conflicting": False, "reason": ""}

    def generate_section(self, section_input: dict[str, object]) -> str:
        section = section_input["section"]
        assert isinstance(section, dict)
        title = str(section["title"])
        evidence = section.get("approved_evidence", [])
        conflicts = section.get("resolved_conflicts", [])

        lines = [f"## {title}", ""]
        if not evidence:
            lines.append(INSUFFICIENT_EVIDENCE_MESSAGE)
            lines.append("")
            return "\n".join(lines).strip() + "\n"

        first = evidence[0]
        assert isinstance(first, dict)
        lower_title = title.lower()
        if lower_title == "executive summary":
            lines.append(
                "Current approved evidence supports a cautious positive view because "
                f"{str(first['claim']).rstrip('.').lower()} [{first['id']}]"
            )
            if len(evidence) > 1:
                second = evidence[1]
                assert isinstance(second, dict)
                lines.append("")
                lines.append(
                    "The main qualification is that "
                    f"{str(second['claim']).rstrip('.').lower()} [{second['id']}]"
                )
        elif lower_title == "key risks and counterpoints":
            primary = next(
                (
                    item
                    for item in evidence
                    if isinstance(item, dict)
                    and any(keyword in str(item.get("claim", "")).lower() for keyword in ("concentration", "risk", "warned", "warning"))
                ),
                evidence[0],
            )
            assert isinstance(primary, dict)
            lines.append(
                "The principal downside risk is that "
                f"{str(primary['claim']).rstrip('.').lower()} [{primary['id']}]"
            )
            if len(evidence) > 1:
                secondary = next(
                    (
                        item
                        for item in evidence
                        if isinstance(item, dict)
                        and item.get("id") != primary["id"]
                        and any(keyword in str(item.get("claim", "")).lower() for keyword in RISK_SECTION_PRIORITY_KEYWORDS)
                    ),
                    next((item for item in evidence if isinstance(item, dict) and item.get("id") != primary["id"]), evidence[1]),
                )
                assert isinstance(secondary, dict)
                lines.append("")
                lines.append(
                    "A second material counterpoint is that "
                    f"{str(secondary['claim']).rstrip('.').lower()} [{secondary['id']}]"
                )
        elif lower_title == "recommendation":
            lines.append(
                "The approved record supports a cautious positive recommendation because "
                f"{str(first['claim']).rstrip('.').lower()} [{first['id']}]"
            )
            if len(evidence) > 1:
                second = next(
                    (
                        item
                        for item in evidence[1:]
                        if isinstance(item, dict)
                        and any(keyword in str(item.get("claim", "")).lower() for keyword in RECOMMENDATION_RISK_KEYWORDS)
                    ),
                    evidence[1],
                )
                assert isinstance(second, dict)
                lines.append("")
                lines.append(
                    "That recommendation should be tempered by the fact that "
                    f"{str(second['claim']).rstrip('.').lower()} [{second['id']}]"
                )
        else:
            lines.append(f"{first['claim'].rstrip('.')} [{first['id']}]")

            if len(evidence) > 1:
                second = evidence[1]
                assert isinstance(second, dict)
                lines.append("")
                lines.append(f"{second['claim'].rstrip('.')} [{second['id']}]")

        if conflicts:
            conflict = conflicts[0]
            assert isinstance(conflict, dict)
            kept = [
                item for item in conflict.get("items", [])
                if isinstance(item, dict) and item.get("resolution") == "keep"
            ]
            discarded = [
                item for item in conflict.get("items", [])
                if isinstance(item, dict) and item.get("resolution") == "discard"
            ]
            if lower_title == "key risks and counterpoints" and kept and discarded:
                lines.append("")
                lines.append(
                    "Human review rejected the competing claim from "
                    f"{discarded[0]['id']} and retained {kept[0]['id']} because "
                    f"{conflict.get('user_rationale', 'the reviewer found it more credible')} [{kept[0]['id']}]"
                )
            elif kept:
                lines.append("")
                lines.append(
                    "Human review resolved a conflict in favor of "
                    f"{kept[0]['id']} because {conflict.get('user_rationale', 'the reviewer found it more credible')} "
                    f"[{kept[0]['id']}]"
                )

        lines.append("")
        return "\n".join(lines).strip() + "\n"

    def repair_memo(
        self,
        question: str,
        memo: str,
        approved_items: list[EvidenceItem],
        issues: list[dict[str, str]],
    ) -> str:
        return memo

    def judge_alignment(
        self,
        claim: str,
        evidence: EvidenceItem,
    ) -> AlignmentCheck:
        normalized_claim = re.sub(r"\s+", " ", claim.strip().lower())
        evidence_claim = re.sub(r"\s+", " ", evidence.claim.strip().lower())
        evidence_verbatim = re.sub(r"\s+", " ", evidence.verbatim.strip().lower())
        claim_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", normalized_claim)
            if len(token) > 3
        }
        evidence_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", evidence_verbatim)
            if len(token) > 3
        }
        shared_tokens = claim_tokens & evidence_tokens

        if evidence_claim and evidence_claim in normalized_claim:
            label = "fully_supported"
            explanation = "The memo claim directly restates the cited evidence item."
        elif len(shared_tokens) >= 2:
            label = "partially_supported"
            explanation = "The memo claim overlaps with the cited evidence but is not an exact restatement."
        else:
            label = "not_supported"
            explanation = "The memo claim is not grounded in the cited evidence text."

        return AlignmentCheck(
            claim=claim,
            citation_id=evidence.id,
            alignment=label,
            explanation=explanation,
            source_uri=evidence.source.uri,
        )
