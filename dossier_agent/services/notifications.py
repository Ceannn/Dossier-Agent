from __future__ import annotations

from dossier_agent.models import NotificationRecord, QueueEscalation


def build_notification_from_escalation(escalation: QueueEscalation) -> NotificationRecord:
    target_actor_id = (
        escalation.owner_id
        if escalation.target == "owner"
        else escalation.reviewer_id
        if escalation.target == "reviewer"
        else "system"
    ) or "system"
    title = f"{escalation.severity.title()} escalation for {escalation.target}"
    return NotificationRecord(
        run_id=escalation.run_id,
        actor_id="system",
        target_actor_id=target_actor_id,
        category="queue_escalation",
        channel="dashboard",
        severity=escalation.severity,
        title=title,
        message=escalation.reason,
        payload={
            "question": escalation.question,
            "review_stage": escalation.review_stage,
            "priority": escalation.priority,
            "target": escalation.target,
            "overdue_by_hours": escalation.overdue_by_hours,
            "blocker_age_hours": escalation.blocker_age_hours,
        },
    )


def _dedupe_key(record: NotificationRecord) -> tuple[str | None, str, str, str]:
    return (
        record.run_id,
        record.target_actor_id,
        record.category,
        record.message,
    )


def dedupe_notifications(
    candidates: list[NotificationRecord],
    existing: list[NotificationRecord],
) -> list[NotificationRecord]:
    seen = {
        _dedupe_key(record)
        for record in existing
        if record.status == "pending"
    }
    deduped: list[NotificationRecord] = []
    for record in candidates:
        key = _dedupe_key(record)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped
