from __future__ import annotations

import re
from collections import defaultdict

from dossier_agent.models import EvidenceItem, FinancialFact, FinancialFactIssue, FinancialFactKernelReport, RunState


METRIC_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("customer_concentration", ("customer concentration", "customers represented", "customers accounted", "customer represented")),
    ("operating_income", ("operating income", "operating loss")),
    ("net_income", ("net income", "net loss", "net earnings")),
    ("cash_flow", ("operating cash flow", "free cash flow", "cash flow")),
    ("ebitda", ("adjusted ebitda", "ebitda")),
    ("eps", ("earnings per share", "eps")),
    ("margin", ("gross margin", "operating margin", "margin")),
    ("revenue", ("revenue", "revenues", "sales")),
]
UP_TERMS = ("grew", "growth", "increased", "rose", "improved", "up")
DOWN_TERMS = ("declined", "decreased", "fell", "down", "weakened", "loss", "lower")
FLAT_TERMS = ("flat", "unchanged", "stable")


def _metric_family(text: str) -> tuple[str, str] | None:
    lowered = text.lower()
    for family, patterns in METRIC_PATTERNS:
        for pattern in patterns:
            if re.search(rf"\b{re.escape(pattern)}\b", lowered):
                return family, pattern
    return None


def _basis(text: str) -> str:
    lowered = text.lower()
    if "non-gaap" in lowered or "non gaap" in lowered:
        return "non_gaap"
    if "adjusted" in lowered:
        return "adjusted"
    if "gaap" in lowered:
        return "gaap"
    return "unknown"


def _period(text: str) -> tuple[str, int | None, str | None]:
    lowered = text.lower()
    fy_match = re.search(r"\bfy\s*((?:19|20)\d{2})\b", lowered)
    if fy_match:
        return "annual", int(fy_match.group(1)), None
    year_match = re.search(r"\b(?:fy|fiscal year|annual|year ended|period ended)?\s*((?:19|20)\d{2})\b", lowered)
    year = int(year_match.group(1)) if year_match else None
    quarter_match = re.search(r"\b(q[1-4])\s*((?:19|20)\d{2})?\b", lowered)
    if quarter_match:
        quarter = quarter_match.group(1).upper()
        quarter_year = int(quarter_match.group(2)) if quarter_match.group(2) else year
        return "quarter", quarter_year, quarter
    if re.search(r"\b(first half|second half|1h|2h)\b", lowered):
        return "half", year, None
    if re.search(r"\b(fy|fiscal year|annual|full year|year ended|annual period)\b", lowered):
        return "annual", year, None
    if year:
        return "unknown", year, None
    return "unknown", None, None


def _direction(text: str) -> str:
    lowered = text.lower()
    if any(term in lowered for term in UP_TERMS):
        return "up"
    if any(term in lowered for term in DOWN_TERMS):
        return "down"
    if any(term in lowered for term in FLAT_TERMS):
        return "flat"
    return "unknown"


def _value(text: str) -> tuple[float | None, str]:
    metric_text = re.sub(r"\b(?:19|20)\d{2}\b", "", text)
    money = re.search(r"\$?\s*(-?\d+(?:\.\d+)?)\s*(billion|million|trillion|bn|mm|m)?", metric_text, re.IGNORECASE)
    percent = re.search(r"(-?\d+(?:\.\d+)?)\s*%", metric_text)
    if percent:
        return float(percent.group(1)), "%"
    if money:
        raw = float(money.group(1))
        unit = (money.group(2) or "").lower()
        if unit in {"billion", "bn"}:
            return raw, "billion"
        if unit in {"million", "mm", "m"}:
            return raw, "million"
        if unit == "trillion":
            return raw, "trillion"
    return None, ""


def extract_financial_facts(items: list[EvidenceItem]) -> list[FinancialFact]:
    facts: list[FinancialFact] = []
    for item in items:
        text = f"{item.claim} {item.verbatim}"
        metric = _metric_family(text)
        if metric is None:
            continue
        family, label = metric
        period_type, fiscal_year, fiscal_quarter = _period(text)
        value, unit = _value(text)
        facts.append(
            FinancialFact(
                evidence_id=item.id,
                metric_family=family,  # type: ignore[arg-type]
                metric_label=label,
                basis=_basis(text),  # type: ignore[arg-type]
                period_type=period_type,  # type: ignore[arg-type]
                fiscal_year=fiscal_year,
                fiscal_quarter=fiscal_quarter,
                value=value,
                unit=unit,
                direction=_direction(text),  # type: ignore[arg-type]
                source_uri=item.source.uri,
                claim=item.claim,
            )
        )
    return facts


def _comparable_key(fact: FinancialFact) -> tuple:
    return (
        fact.metric_family,
        fact.period_type,
        fact.fiscal_year,
        fact.fiscal_quarter or "",
        fact.basis,
    )


def _issue(
    issue_type: str,
    title: str,
    detail: str,
    facts: list[FinancialFact],
    recommended_action: str,
    severity: str = "warning",
) -> FinancialFactIssue:
    return FinancialFactIssue(
        issue_type=issue_type,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        title=title,
        detail=detail,
        evidence_ids=sorted({fact.evidence_id for fact in facts}),
        fact_ids=[fact.fact_id for fact in facts],
        recommended_action=recommended_action,
    )


def detect_financial_fact_issues(facts: list[FinancialFact]) -> list[FinancialFactIssue]:
    issues: list[FinancialFactIssue] = []
    by_year: dict[int, list[FinancialFact]] = defaultdict(list)
    for fact in facts:
        if fact.fiscal_year is not None:
            by_year[fact.fiscal_year].append(fact)

    for year, group in by_year.items():
        revenue_like = [fact for fact in group if fact.metric_family == "revenue"]
        net_income_like = [fact for fact in group if fact.metric_family == "net_income"]
        if revenue_like and net_income_like:
            same_values = {
                fact.value
                for fact in [*revenue_like, *net_income_like]
                if fact.value is not None and fact.unit == "%"
            }
            if same_values and len(same_values) == 1:
                issues.append(
                    _issue(
                        "metric_family_mismatch",
                        "Revenue and net income share the same numeric movement",
                        f"Revenue and net income both use {next(iter(same_values))}% in {year}; verify metric family isolation.",
                        [*revenue_like, *net_income_like],
                        "Do not transfer growth rates across revenue and profitability metrics.",
                        severity="critical",
                    )
                )

    by_metric_year: dict[tuple, list[FinancialFact]] = defaultdict(list)
    for fact in facts:
        by_metric_year[(fact.metric_family, fact.fiscal_year)].append(fact)
    for (_, _), group in by_metric_year.items():
        period_types = {fact.period_type for fact in group if fact.period_type != "unknown"}
        if "annual" in period_types and "quarter" in period_types:
            issues.append(
                _issue(
                    "period_mismatch",
                    "Annual and quarterly facts coexist for the same metric",
                    "The same metric family has annual and quarterly facts in the same fiscal year.",
                    group,
                    "Keep quarter and full-year comparisons separate unless explicitly normalized.",
                    severity="warning",
                )
            )
        bases = {fact.basis for fact in group if fact.basis != "unknown"}
        if len(bases) > 1:
            issues.append(
                _issue(
                    "basis_mismatch",
                    "GAAP and adjusted/non-GAAP bases coexist",
                    f"Metric family mixes bases: {sorted(bases)}.",
                    group,
                    "Label GAAP and adjusted/non-GAAP facts separately; do not resolve them as direct contradictions.",
                    severity="warning",
                )
            )

    comparable: dict[tuple, list[FinancialFact]] = defaultdict(list)
    for fact in facts:
        comparable[_comparable_key(fact)].append(fact)
    for group in comparable.values():
        directions = {fact.direction for fact in group if fact.direction != "unknown"}
        if len(directions) > 1:
            issues.append(
                _issue(
                    "direction_mismatch",
                    "Comparable facts disagree on direction",
                    f"Comparable facts use different directions: {sorted(directions)}.",
                    group,
                    "Treat as a direct financial conflict requiring review.",
                    severity="critical",
                )
            )
        values = {fact.value for fact in group if fact.value is not None}
        units = {fact.unit for fact in group if fact.value is not None}
        if len(values) > 1 and len(units) <= 1:
            issues.append(
                _issue(
                    "value_mismatch",
                    "Comparable facts disagree on numeric value",
                    f"Comparable facts use different values: {sorted(values)} {next(iter(units), '')}.",
                    group,
                    "Require reviewer resolution or source prioritization before generation.",
                    severity="critical",
                )
            )
    return issues


def build_financial_fact_kernel_report(state: RunState) -> FinancialFactKernelReport:
    facts = extract_financial_facts([item for item in state.evidence_items if item.status == "active"])
    issues = detect_financial_fact_issues(facts)
    critical = len([issue for issue in issues if issue.severity == "critical"])
    by_metric: dict[str, int] = defaultdict(int)
    by_basis: dict[str, int] = defaultdict(int)
    by_period: dict[str, int] = defaultdict(int)
    for fact in facts:
        by_metric[fact.metric_family] += 1
        by_basis[fact.basis] += 1
        by_period[fact.period_type] += 1
    return FinancialFactKernelReport(
        run_id=state.run_id,
        fact_count=len(facts),
        issue_count=len(issues),
        critical_issues=critical,
        facts=facts,
        issues=issues,
        summary={
            "by_metric_family": dict(sorted(by_metric.items())),
            "by_basis": dict(sorted(by_basis.items())),
            "by_period_type": dict(sorted(by_period.items())),
        },
    )
