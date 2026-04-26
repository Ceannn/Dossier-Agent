from __future__ import annotations

from dossier_agent.models import SLAPolicyOverrideRecord, SLAPolicyRule, SLAPolicySummary


DEFAULT_SLA_RULES = [
    SLAPolicyRule(priority="low", owner_wait_hours=48.0, reviewer_wait_hours=48.0, overdue_critical_hours=48.0),
    SLAPolicyRule(priority="normal", owner_wait_hours=24.0, reviewer_wait_hours=24.0, overdue_critical_hours=24.0),
    SLAPolicyRule(priority="high", owner_wait_hours=12.0, reviewer_wait_hours=12.0, overdue_critical_hours=12.0),
    SLAPolicyRule(priority="urgent", owner_wait_hours=4.0, reviewer_wait_hours=4.0, overdue_critical_hours=4.0),
]


def get_sla_policy(actor_id: str | None = None) -> SLAPolicySummary:
    return SLAPolicySummary(actor_id=actor_id, rules=DEFAULT_SLA_RULES)


def rule_for_priority(priority: str) -> SLAPolicyRule:
    for rule in DEFAULT_SLA_RULES:
        if rule.priority == priority:
            return rule
    return DEFAULT_SLA_RULES[1]


def apply_policy_overrides(
    actor_id: str | None,
    overrides: list[SLAPolicyOverrideRecord],
) -> SLAPolicySummary:
    base_rules = {
        rule.priority: SLAPolicyRule.model_validate(rule.model_dump(mode="json"))
        for rule in DEFAULT_SLA_RULES
    }
    for override in overrides:
        if actor_id is not None and override.actor_id != actor_id:
            continue
        current = base_rules.get(override.priority)
        if current is None:
            continue
        if override.owner_wait_hours is not None:
            current.owner_wait_hours = override.owner_wait_hours
        if override.reviewer_wait_hours is not None:
            current.reviewer_wait_hours = override.reviewer_wait_hours
        if override.overdue_critical_hours is not None:
            current.overdue_critical_hours = override.overdue_critical_hours
    return SLAPolicySummary(actor_id=actor_id, rules=list(base_rules.values()))


def rule_for_priority_from_summary(summary: SLAPolicySummary, priority: str) -> SLAPolicyRule:
    for rule in summary.rules:
        if rule.priority == priority:
            return rule
    return rule_for_priority(priority)
