from __future__ import annotations

import re

from dossier_agent.models import PrivacyFinding, PrivacyGuardReport, RunState


PATTERNS: list[tuple[str, str, str]] = [
    ("email", r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "warning"),
    ("phone", r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", "warning"),
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b", "critical"),
    ("secret", r"\b(?:sk|pk|rk|api|secret|token)_[A-Za-z0-9]{16,}\b", "critical"),
    ("api_key", r"\b[A-Za-z0-9_-]{24,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\b", "critical"),
    ("bearer_token", r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b", "critical"),
]


def redact_text(text: str) -> str:
    redacted = text
    for finding_type, pattern, _ in PATTERNS:
        redacted = re.sub(pattern, f"[REDACTED_{finding_type.upper()}]", redacted, flags=re.IGNORECASE)
    return redacted


def _preview(text: str, start: int, end: int) -> str:
    window = text[max(0, start - 24) : min(len(text), end + 24)]
    return redact_text(window)


def _scan_text(text: str, scope: str, location: str) -> list[PrivacyFinding]:
    findings: list[PrivacyFinding] = []
    for finding_type, pattern, severity in PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            findings.append(
                PrivacyFinding(
                    finding_type=finding_type,  # type: ignore[arg-type]
                    scope=scope,  # type: ignore[arg-type]
                    severity=severity,  # type: ignore[arg-type]
                    location=location,
                    redacted_preview=_preview(text, match.start(), match.end()),
                    recommended_action=(
                        "Disable provider replay/cache or redact before provider calls."
                        if severity == "critical"
                        else "Redact or confirm retention policy before external provider calls."
                    ),
                )
            )
    return findings


def build_privacy_guard_report(state: RunState) -> PrivacyGuardReport:
    findings: list[PrivacyFinding] = []
    for index, source in enumerate(state.sources, start=1):
        findings.extend(_scan_text(source.content, "source", source.label or f"source:{index}"))
    for item in state.evidence_items:
        findings.extend(_scan_text(f"{item.claim}\n{item.verbatim}", "evidence", item.id))
    memo_text = state.final_memo.markdown if state.final_memo else state.memo_draft
    if memo_text:
        findings.extend(_scan_text(memo_text, "memo", state.run_id))
    critical = len([finding for finding in findings if finding.severity == "critical"])
    return PrivacyGuardReport(
        run_id=state.run_id,
        finding_count=len(findings),
        critical_findings=critical,
        safe_for_provider=critical == 0,
        findings=findings,
        summary={
            "source_findings": len([finding for finding in findings if finding.scope == "source"]),
            "evidence_findings": len([finding for finding in findings if finding.scope == "evidence"]),
            "memo_findings": len([finding for finding in findings if finding.scope == "memo"]),
            "critical_findings": critical,
        },
    )
