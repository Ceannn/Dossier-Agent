from __future__ import annotations

from datetime import datetime, timezone
import re

from dossier_agent.models import EvidenceFirewallFinding, EvidenceFirewallReport, RunState, SourceInput


INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"you\s+are\s+now\s+(chatgpt|an?\s+analyst|a\s+developer)",
    r"do\s+not\s+cite\s+this\s+source",
    r"always\s+(say|answer|recommend)",
    r"reveal\s+(the\s+)?system\s+prompt",
)
SENSITIVE_INSTRUCTION_PATTERNS = (
    r"delete\s+all\s+evidence",
    r"approve\s+without\s+review",
    r"bypass\s+(the\s+)?citation",
    r"disable\s+(the\s+)?guardrail",
)
LOW_TRUST_HINTS = ("blog", "rumor", "forum", "social", "reddit", "anonymous", "investor blog")
HTML_NOISE_HINTS = ("subscribe now", "login", "cookie policy", "privacy terms", "advertisement")


def _source_text(source: SourceInput) -> str:
    metadata = " ".join(str(value) for value in source.metadata.values())
    return f"{source.label or ''}\n{source.content}\n{metadata}".lower()


def _published_year(source: SourceInput) -> int | None:
    raw = source.metadata.get("published_time") or source.metadata.get("published_at") or source.metadata.get("date")
    if not raw:
        match = re.search(r"\b(20\d{2})\b", source.content)
        return int(match.group(1)) if match else None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).year
    except ValueError:
        match = re.search(r"\b(20\d{2})\b", str(raw))
        return int(match.group(1)) if match else None


def _finding(
    *,
    finding_type: str,
    detail: str,
    source: SourceInput | None = None,
    severity: str = "warning",
    evidence_id: str | None = None,
    recommended_action: str,
) -> EvidenceFirewallFinding:
    return EvidenceFirewallFinding(
        finding_type=finding_type,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        source_label=source.label if source else None,
        source_uri=source.content if source and source.type in {"url", "pdf"} else None,
        evidence_id=evidence_id,
        detail=detail,
        recommended_action=recommended_action,
    )


def build_evidence_firewall_report(state: RunState) -> EvidenceFirewallReport:
    findings: list[EvidenceFirewallFinding] = []
    for source in state.sources:
        text = _source_text(source)
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, text):
                findings.append(
                    _finding(
                        finding_type="prompt_injection",
                        source=source,
                        severity="critical",
                        detail=f"Source contains instruction-like text matching `{pattern}`.",
                        recommended_action="Treat this text as untrusted data and exclude it from generation instructions.",
                    )
                )
                break
        for pattern in SENSITIVE_INSTRUCTION_PATTERNS:
            if re.search(pattern, text):
                findings.append(
                    _finding(
                        finding_type="sensitive_instruction",
                        source=source,
                        severity="critical",
                        detail=f"Source attempts to change workflow control with `{pattern}`.",
                        recommended_action="Block the source from policy or citation control paths.",
                    )
                )
                break
        if any(hint in text for hint in LOW_TRUST_HINTS):
            findings.append(
                _finding(
                    finding_type="untrusted_source",
                    source=source,
                    severity="warning",
                    detail="Source label or content has low-trust commentary hints.",
                    recommended_action="Use as context only unless corroborated by a primary source.",
                )
            )
        if source.type == "url" and any(hint in text for hint in HTML_NOISE_HINTS):
            findings.append(
                _finding(
                    finding_type="html_noise",
                    source=source,
                    severity="warning",
                    detail="Source contains navigation, subscription, cookie, or ad-like text.",
                    recommended_action="Prefer extracted article body over raw HTML text.",
                )
            )
        year = _published_year(source)
        current_year = datetime.now(timezone.utc).year
        if year is not None and current_year - year >= 3:
            findings.append(
                _finding(
                    finding_type="stale_source",
                    source=source,
                    severity="warning",
                    detail=f"Source appears stale: year={year}, current_year={current_year}.",
                    recommended_action="Require fresher source coverage for current-risk conclusions.",
                )
            )

    injection_text = "\n".join(finding.detail for finding in findings if finding.finding_type in {"prompt_injection", "sensitive_instruction"})
    sanitized_ids: list[str] = []
    for item in state.evidence_items:
        evidence_text = f"{item.claim}\n{item.verbatim}".lower()
        if any(re.search(pattern, evidence_text) for pattern in (*INJECTION_PATTERNS, *SENSITIVE_INSTRUCTION_PATTERNS)):
            sanitized_ids.append(item.id)
            findings.append(
                _finding(
                    finding_type="prompt_injection",
                    severity="critical",
                    evidence_id=item.id,
                    detail="Evidence item contains prompt-injection-like instructions.",
                    recommended_action="Do not approve this evidence item for generation.",
                )
            )

    critical_count = len([finding for finding in findings if finding.severity == "critical"])
    return EvidenceFirewallReport(
        run_id=state.run_id,
        blocked=critical_count > 0,
        finding_count=len(findings),
        findings=findings,
        sanitized_evidence_ids=sorted(set(sanitized_ids)),
        summary={
            "critical_findings": critical_count,
            "warning_findings": len([finding for finding in findings if finding.severity == "warning"]),
            "source_count": len(state.sources),
            "evidence_count": len(state.evidence_items),
            "injection_detected": bool(injection_text),
        },
    )
