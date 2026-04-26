from __future__ import annotations

import json
from datetime import datetime, time
from typing import Any

import httpx
import streamlit as st


API_BASE = "http://127.0.0.1:8000/api"


def get_client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=30.0)


def ensure_state() -> None:
    st.session_state.setdefault("selected_run_id", None)
    st.session_state.setdefault("create_source_count", 1)
    st.session_state.setdefault("actor_id", "owner-1")


def set_selected_run(run_id: str) -> None:
    st.session_state["selected_run_id"] = run_id


def api_get(path: str) -> Any:
    with get_client() as client:
        response = client.get(path, headers={"X-Dossier-Actor": st.session_state.get("actor_id", "")})
        response.raise_for_status()
        return response.json()


def api_post(path: str, payload: dict[str, Any] | None = None) -> Any:
    with get_client() as client:
        response = client.post(path, json=payload, headers={"X-Dossier-Actor": st.session_state.get("actor_id", "")})
        response.raise_for_status()
        return response.json()


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --bg: #f5f0e8;
          --paper: #fffaf1;
          --ink: #1f2528;
          --muted: #6d6a62;
          --accent: #8f2d24;
          --accent-soft: rgba(143, 45, 36, 0.12);
          --line: rgba(31, 37, 40, 0.12);
        }
        .stApp {
          background:
            radial-gradient(circle at top left, rgba(143, 45, 36, 0.12), transparent 32%),
            radial-gradient(circle at bottom right, rgba(44, 87, 112, 0.12), transparent 28%),
            var(--bg);
          color: var(--ink);
        }
        h1, h2, h3 {
          font-family: "Avenir Next", "Trebuchet MS", sans-serif;
          letter-spacing: 0.02em;
        }
        .eyebrow {
          text-transform: uppercase;
          letter-spacing: 0.18em;
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.2rem;
        }
        .hero {
          background: linear-gradient(135deg, rgba(255,250,241,0.95), rgba(250,236,226,0.92));
          border: 1px solid var(--line);
          border-radius: 20px;
          padding: 1.2rem 1.3rem;
          box-shadow: 0 18px 40px rgba(31, 37, 40, 0.08);
          margin-bottom: 1rem;
        }
        .card {
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 16px;
          padding: 0.9rem 1rem;
          box-shadow: 0 10px 24px rgba(31, 37, 40, 0.05);
          margin-bottom: 0.8rem;
        }
        .metric-card {
          background: rgba(255, 250, 241, 0.82);
          border-left: 4px solid var(--accent);
        }
        .danger-card {
          background: linear-gradient(180deg, rgba(143,45,36,0.10), rgba(255,250,241,0.92));
          border-color: rgba(143, 45, 36, 0.2);
        }
        .soft-label {
          color: var(--muted);
          font-size: 0.9rem;
        }
        .code-block {
          font-family: "IBM Plex Mono", "SFMono-Regular", monospace;
          font-size: 0.86rem;
          white-space: pre-wrap;
          background: rgba(31, 37, 40, 0.04);
          padding: 0.75rem;
          border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Evidence-Governed Memo Agent</div>
          <h1 style="margin:0;">Dossier Agent Control Room</h1>
          <p style="margin:0.35rem 0 0 0;color:#6d6a62;">
            Review conflicts, regenerate sections, and inspect trust-layer evals from one surface.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_runs_panel() -> None:
    st.subheader("Runs")
    try:
        runs = api_get("/runs")
    except Exception as exc:
        st.error(f"Failed to load runs: {exc}")
        return

    if not runs:
        st.info("No runs yet.")
        return

    for run in runs:
        cols = st.columns([5, 2, 2, 1.2])
        with cols[0]:
            st.markdown(
                f"""
                <div class="card metric-card">
                  <div class="eyebrow">Run</div>
                  <strong>{run["question"]}</strong><br/>
                  <span class="soft-label">{run["run_id"]}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cols[1]:
            st.markdown(f"**Status**  \n`{run['status']}`")
            st.markdown(f"**Step**  \n`{run['current_step']}`")
        with cols[2]:
            st.markdown(f"**Updated**  \n{run['updated_at'][:19]}")
            st.markdown(f"**Artifact**  \n{run['has_final_artifact']}")
        with cols[3]:
            if st.button("Open", key=f"open_run_{run['run_id']}"):
                set_selected_run(run["run_id"])
                st.rerun()


def render_queue_panel() -> None:
    st.subheader("Review Queue")
    try:
        queue = api_get("/review-queue")
        analytics = api_get("/review-queue/analytics")
        escalations = api_get("/review-queue/escalations")
        notifications = api_get("/notifications")
    except Exception as exc:
        st.error(f"Failed to load queue: {exc}")
        return

    metrics = st.columns(5)
    metrics[0].metric("Needs My Action", analytics["needs_my_action"])
    metrics[1].metric("Needs My Review", analytics["needs_my_review"])
    metrics[2].metric("Overdue", analytics["overdue_runs"])
    metrics[3].metric("Due Soon", analytics["due_soon_runs"])
    metrics[4].metric("Bottleneck", analytics["bottleneck_stage"])

    st.caption(
        f"avg owner review {analytics['avg_owner_review_hours']}h | "
        f"avg reviewer review {analytics['avg_reviewer_review_hours']}h | "
        f"avg completion {analytics['avg_completion_hours']}h"
    )

    with st.expander("Reviewer Load", expanded=False):
        for item in analytics["reviewer_load"]:
            st.write(
                f"{item['reviewer_id']}: pending={item['pending_reviews']} "
                f"overdue={item['overdue_reviews']} completed={item['completed_runs']}"
            )

    with st.expander(f"Escalations ({len(escalations)})", expanded=bool(escalations)):
        dispatch_cols = st.columns([1.3, 4])
        if dispatch_cols[0].button("Dispatch Notifications"):
            try:
                dispatch = api_post("/review-queue/notifications/send")
            except Exception as exc:
                st.error(f"Failed to dispatch notifications: {exc}")
            else:
                st.success(f"Sent {dispatch['sent_count']} notification(s).")
                st.rerun()
        if not escalations:
            st.caption("No escalations right now.")
        for item in escalations:
            st.markdown(
                f"""
                <div class="card {'danger-card' if item['severity'] == 'critical' else ''}">
                  <div class="eyebrow">{item['severity']} / {item['target']}</div>
                  <strong>{item['question']}</strong><br/>
                  <span class="soft-label">{item['run_id']}</span><br/>
                  <span class="soft-label">
                    priority={item['priority']} | stage={item['review_stage']} |
                    overdue_by={item['overdue_by_hours']}h | blocker_age={item['blocker_age_hours']}h
                  </span>
                  <div style="margin-top:0.35rem;">{item['reason']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander(f"Notification Log ({len(notifications)})", expanded=False):
        if not notifications:
            st.caption("No notifications for this actor.")
        for record in notifications:
            st.markdown(
                f"""
                <div class="card {'danger-card' if record['severity'] == 'critical' else ''}">
                  <div class="eyebrow">{record['category']} / {record['severity']}</div>
                  <strong>{record['title']}</strong><br/>
                  <span class="soft-label">
                    target={record['target_actor_id']} | status={record['status']} |
                    created={record['created_at'][:19]}
                  </span>
                  <div style="margin-top:0.35rem;">{record['message']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if record["status"] == "pending":
                if st.button("Acknowledge", key=f"ack_{record['notification_id']}"):
                    try:
                        api_post(f"/notifications/{record['notification_id']}/acknowledge")
                    except Exception as exc:
                        st.error(f"Failed to acknowledge notification: {exc}")
                    else:
                        st.success("Notification acknowledged.")
                        st.rerun()

    buckets = [
        ("Needs My Action", queue["needs_my_action"]),
        ("Needs My Review", queue["needs_my_review"]),
        ("Returned To Me", queue["returned_to_me"]),
        ("Completed Recently", queue["completed_recently"]),
    ]
    for title, items in buckets:
        with st.expander(f"{title} ({len(items)})", expanded=title != "Completed Recently"):
            if not items:
                st.caption("No runs in this bucket.")
                continue
            for item in items:
                cols = st.columns([5, 2, 2, 2, 1])
                with cols[0]:
                    st.markdown(f"**{item['question']}**  \n`{item['run_id']}`")
                    st.caption(f"owner={item.get('owner_id')} reviewer={item.get('reviewer_id')}")
                with cols[1]:
                    st.write(f"stage: `{item['review_stage']}`")
                    st.write(f"status: `{item['status']}`")
                with cols[2]:
                    st.write(f"priority: `{item['priority']}`")
                    st.write(f"age: `{item['age_hours']}h`")
                with cols[3]:
                    due_label = item["due_at"][:16] if item.get("due_at") else "none"
                    overdue_label = "overdue" if item.get("overdue") else "on track"
                    st.write(f"due: `{due_label}`")
                    st.write(f"risk: `{overdue_label}`")
                with cols[4]:
                    if st.button("Open", key=f"queue_open_{title}_{item['run_id']}"):
                        set_selected_run(item["run_id"])
                        st.rerun()


def render_portfolio_panel() -> None:
    st.subheader("Portfolio Dashboard")
    try:
        dashboard = api_get("/portfolio/dashboard")
        exemplars = api_get("/portfolio/exemplars")
        health = api_get("/portfolio/health")
        scorecards = api_get("/portfolio/scorecards")
        benchmark = api_get("/portfolio/provider-benchmark")
        digests = api_get("/portfolio/digests")
        benchmark_history = api_get("/portfolio/provider-benchmark/history")
        ops_history = api_get("/ops/history")
        policy = api_get("/ops/policy")
        policy_overrides = api_get("/ops/policy/overrides")
        anomaly_log = api_get("/ops/anomalies")
        try:
            trend_export = api_get("/portfolio/trends/export")
        except Exception:
            trend_export = None
        try:
            benchmark_diff = api_get("/portfolio/provider-benchmark/compare/latest")
        except Exception:
            benchmark_diff = None
        try:
            benchmark_narrative = api_get("/portfolio/provider-benchmark/narrative/latest")
        except Exception:
            benchmark_narrative = None
        try:
            weekly_report = api_get("/ops/reports/weekly")
        except Exception:
            weekly_report = None
        weekly_report_history = api_get("/ops/reports/weekly/history")
        try:
            digest_diff = api_get("/portfolio/digests/compare/latest")
        except Exception:
            digest_diff = None
        try:
            anomalies = api_get("/ops/anomalies/latest")
        except Exception:
            anomalies = []
    except Exception as exc:
        st.error(f"Failed to load portfolio dashboard: {exc}")
        return

    actions = st.columns([1.2, 1.2, 1.4, 2.8, 1.4])
    if actions[2].button("Run Ops Cycle"):
        try:
            cycle = api_post("/ops/run-cycle")
        except Exception as exc:
            st.error(f"Failed to run ops cycle: {exc}")
        else:
            st.success(
                f"Ops cycle finished: notifications={cycle['total_notifications']} "
                f"digests={cycle['digests_created']} benchmarks={cycle['benchmarks_exported']}"
            )
            st.rerun()
    if actions[3].button("Run Team Ops Cycle"):
        try:
            cycle = api_post("/ops/run-cycle/all")
        except Exception as exc:
            st.error(f"Failed to run team ops cycle: {exc}")
        else:
            st.success(
                f"Team ops cycle finished: actors={cycle['actor_count']} "
                f"notifications={cycle['total_notifications']}"
            )
            st.rerun()
    if actions[0].button("Generate Digest"):
        try:
            api_post("/portfolio/digests/generate")
        except Exception as exc:
            st.error(f"Failed to generate digest: {exc}")
        else:
            st.success("Generated portfolio digest.")
            st.rerun()
    if actions[1].button("Export Benchmark"):
        try:
            api_post("/portfolio/provider-benchmark/export")
        except Exception as exc:
            st.error(f"Failed to export benchmark snapshot: {exc}")
        else:
            st.success("Exported benchmark snapshot.")
            st.rerun()
    if actions[4].button("Export Weekly Report"):
        try:
            api_post("/ops/reports/weekly/export")
        except Exception as exc:
            st.error(f"Failed to export weekly report: {exc}")
        else:
            st.success("Exported weekly report.")
            st.rerun()

    top = st.columns(5)
    top[0].metric("Completion Rate", f"{dashboard['completion_rate']}%")
    top[1].metric("Open Runs", dashboard["open_runs"])
    top[2].metric("Avg Completion", f"{dashboard['avg_completion_hours']}h")
    top[3].metric("Eval Coverage", f"{dashboard['eval_coverage_rate']}%")
    top[4].metric("Citation Clean", f"{dashboard['citation_clean_rate']}%")

    second = st.columns(5)
    second[0].metric("Avg Evidence / Run", dashboard["avg_evidence_per_run"])
    second[1].metric("Avg Conflicts / Run", dashboard["avg_conflicts_per_run"])
    second[2].metric("Avg Returns / Completed", dashboard["avg_returns_per_completed_run"])
    second[3].metric("Urgent Completion", f"{dashboard['urgent_completion_rate']}%")
    second[4].metric("Fully Audited Runs", dashboard["fully_audited_run_count"])

    st.markdown("### Portfolio Health")
    health_cols = st.columns(5)
    health_cols[0].metric("Overdue Open", health["overdue_open_runs"])
    health_cols[1].metric("Fallback-Heavy", health["fallback_heavy_runs"])
    health_cols[2].metric("Unstable Runs", health["unstable_run_count"])
    health_cols[3].metric("Avg Provider Call", f"{health['avg_provider_call_ms']} ms")
    health_cols[4].metric("Audit Coverage", f"{health['audit_coverage_rate']}%")
    for risk in health["top_risks"]:
        st.caption(f"- {risk}")

    with st.expander("SLA Policy", expanded=False):
        for rule in policy["rules"]:
            st.write(
                f"{rule['priority']}: owner={rule['owner_wait_hours']}h "
                f"reviewer={rule['reviewer_wait_hours']}h critical_overdue={rule['overdue_critical_hours']}h"
            )
        if policy_overrides:
            st.caption("Overrides")
            for item in policy_overrides:
                st.write(
                    f"{item['priority']}: owner={item['owner_wait_hours']} reviewer={item['reviewer_wait_hours']} "
                    f"critical={item['overdue_critical_hours']}"
                )
        with st.form("policy_override_form"):
            priority = st.selectbox("Override Priority", ["low", "normal", "high", "urgent"], key="policy_priority")
            cols = st.columns(3)
            owner_wait = cols[0].number_input("Owner Wait h", min_value=0.0, value=24.0, step=1.0)
            reviewer_wait = cols[1].number_input("Reviewer Wait h", min_value=0.0, value=24.0, step=1.0)
            critical_wait = cols[2].number_input("Critical Overdue h", min_value=0.0, value=24.0, step=1.0)
            if st.form_submit_button("Save Policy Override"):
                try:
                    api_post(
                        "/ops/policy/override",
                        {
                            "priority": priority,
                            "owner_wait_hours": owner_wait,
                            "reviewer_wait_hours": reviewer_wait,
                            "overdue_critical_hours": critical_wait,
                        },
                    )
                except Exception as exc:
                    st.error(f"Failed to save policy override: {exc}")
                else:
                    st.success("Saved policy override.")
                    st.rerun()

    st.markdown("### Latest Anomalies")
    if not anomalies:
        st.caption("No anomalies detected from the latest comparison.")
    for item in anomalies:
        st.markdown(
            f"""
            <div class="card {'danger-card' if item['severity'] == 'critical' else ''}">
              <div class="eyebrow">{item['category']} / {item['severity']}</div>
              <strong>{item['title']}</strong><br/>
              <span class="soft-label">
                metric={item['metric']} | previous={item['previous_value']} | current={item['current_value']}
              </span>
              <div style="margin-top:0.35rem;">{item['detail']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander(f"Anomaly Log ({len(anomaly_log)})", expanded=False):
        if not anomaly_log:
            st.caption("No persisted anomalies yet.")
        for item in anomaly_log:
            st.markdown(
                f"""
                <div class="card {'danger-card' if item['severity'] == 'critical' else ''}">
                  <div class="eyebrow">{item['category']} / {item['severity']}</div>
                  <strong>{item['title']}</strong><br/>
                  <span class="soft-label">
                    status={item['status']} | metric={item['metric']} |
                    previous={item['previous_value']} | current={item['current_value']}
                  </span>
                  <div style="margin-top:0.35rem;">{item['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if item["status"] == "pending":
                cols = st.columns(2)
                if cols[0].button("Acknowledge Anomaly", key=f"ack_anomaly_{item['anomaly_id']}"):
                    try:
                        api_post(f"/ops/anomalies/{item['anomaly_id']}/acknowledge")
                    except Exception as exc:
                        st.error(f"Failed to acknowledge anomaly: {exc}")
                    else:
                        st.success("Anomaly acknowledged.")
                        st.rerun()
                resolution_note = cols[1].text_input("Resolution Note", key=f"resolve_note_{item['anomaly_id']}")
                if st.button("Resolve Anomaly", key=f"resolve_anomaly_{item['anomaly_id']}"):
                    try:
                        api_post(
                            f"/ops/anomalies/{item['anomaly_id']}/resolve",
                            {"resolution_note": resolution_note},
                        )
                    except Exception as exc:
                        st.error(f"Failed to resolve anomaly: {exc}")
                    else:
                        st.success("Anomaly resolved.")
                        st.rerun()

    left, right = st.columns([1.1, 1.2])
    with left:
        st.markdown("### Stage Mix")
        st.json(dashboard["stage_mix"])
        st.markdown("### Priority Mix")
        st.json(dashboard["priority_mix"])
    with right:
        st.markdown("### Exemplar Runs")
        if not exemplars:
            st.info("No exemplar runs yet.")
        for exemplar in exemplars:
            st.markdown(
                f"""
                <div class="card {'danger-card' if exemplar['label'] == 'attention_needed' else ''}">
                  <div class="eyebrow">{exemplar['label']}</div>
                  <strong>{exemplar['question']}</strong><br/>
                  <span class="soft-label">{exemplar['run_id']}</span><br/>
                  <span class="soft-label">
                    priority={exemplar['priority']} |
                    stage={exemplar['review_stage']} |
                    blocker={exemplar['current_blocker']}
                  </span>
                  <div style="margin-top:0.35rem;">{exemplar['reason']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cols = st.columns([1.2, 1.2, 1.2, 1])
            cols[0].caption(f"conflicts={exemplar['conflict_count']}")
            cols[1].caption(f"evals={len(exemplar['eval_types'])}")
            cols[2].caption(f"returns={exemplar['return_count']}")
            if cols[3].button("Open", key=f"portfolio_open_{exemplar['run_id']}"):
                set_selected_run(exemplar["run_id"])
                st.rerun()

    with st.expander(f"Actor Scorecards ({len(scorecards)})", expanded=False):
        if not scorecards:
            st.caption("No actor scorecards yet.")
        for card in scorecards:
            st.markdown(
                f"**{card['actor_id']}**  \nroles=`{', '.join(card['role_mix'])}`  \n"
                f"completion=`{card['completion_rate']}%` owner_wait=`{card['avg_owner_wait_hours']}h` "
                f"reviewer_wait=`{card['avg_reviewer_wait_hours']}h` returns=`{card['return_count']}` "
                f"audit=`{card['audit_coverage_rate']}%`"
            )

    st.markdown("### Provider Benchmark")
    if not benchmark:
        st.caption("No provider benchmark rows yet.")
    for row in benchmark:
        st.markdown(
            f"""
            <div class="card">
              <div class="eyebrow">{row['provider_mode']} / {row['provider_profile']}</div>
              <strong>{row['provider_model']}</strong><br/>
              <span class="soft-label">
                runs={row['run_count']} | completed={row['completed_runs']} | completion={row['completion_rate']}%
              </span><br/>
              <span class="soft-label">
                avg_call={row['avg_completed_call_ms']} ms | fallback={row['avg_fallback_rate']}% |
                error={row['avg_error_rate']}% | unstable={row['unstable_run_count']}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander(f"Digest History ({len(digests)})", expanded=False):
        if not digests:
            st.caption("No portfolio digests yet.")
        for digest in digests:
            with st.container(border=True):
                st.markdown(f"**{digest['title']}**  \n`{digest['created_at'][:19]}`")
                st.caption(json.dumps(digest["summary"], ensure_ascii=False))
                st.markdown(digest["markdown"])

    with st.expander("Latest Digest Diff", expanded=False):
        if not digest_diff:
            st.caption("Need at least two digests to compare.")
        else:
            for metric in digest_diff["metrics"]:
                st.write(
                    f"{metric['metric']}: {metric['previous_value']} -> {metric['current_value']} "
                    f"({metric['delta']}, {metric['direction']})"
                )
            if digest_diff["markdown_diff"]:
                st.text(digest_diff["markdown_diff"])

    with st.expander("Trend Export", expanded=False):
        if not trend_export:
            st.caption("Need digest history to build trend export.")
        else:
            for point in trend_export["digest_points"]:
                st.write(
                    f"{point['label']}: completion={point['completion_rate']} "
                    f"open={point['open_runs']} overdue={point['overdue_open_runs']} "
                    f"audit={point['audit_coverage_rate']}"
                )
            st.text(trend_export["csv"])

    with st.expander("Latest Benchmark Diff", expanded=False):
        if not benchmark_diff:
            st.caption("Need at least two benchmark snapshots to compare.")
        else:
            for row in benchmark_diff["rows"]:
                st.markdown(f"**{row['provider_model']} / {row['provider_profile']}**")
                for metric in row["metrics"]:
                    st.write(
                        f"{metric['metric']}: {metric['previous_value']} -> {metric['current_value']} "
                        f"({metric['delta']}, {metric['direction']})"
                    )

    with st.expander("Benchmark Narrative", expanded=False):
        if not benchmark_narrative:
            st.caption("Need benchmark data to build narrative.")
        else:
            st.markdown(benchmark_narrative["markdown"])

    with st.expander("Weekly Ops Report", expanded=False):
        if not weekly_report:
            st.caption("Need enough trend and benchmark history to build weekly report.")
        else:
            st.caption(json.dumps(weekly_report["summary"], ensure_ascii=False))
            st.markdown(weekly_report["markdown"])

    with st.expander(f"Weekly Report History ({len(weekly_report_history)})", expanded=False):
        if not weekly_report_history:
            st.caption("No weekly reports exported yet.")
        for report in weekly_report_history:
            with st.container(border=True):
                st.markdown(f"**{report['title']}**  \n`{report['created_at'][:19]}`")
                st.caption(json.dumps(report["summary"], ensure_ascii=False))
                st.markdown(report["markdown"])

    with st.expander(f"Benchmark Snapshot History ({len(benchmark_history)})", expanded=False):
        if not benchmark_history:
            st.caption("No benchmark snapshots yet.")
        for snapshot in benchmark_history:
            with st.container(border=True):
                st.markdown(f"**{snapshot['title']}**  \n`{snapshot['created_at'][:19]}`")
                st.markdown(snapshot["markdown"])

    with st.expander(f"Ops Timeline ({len(ops_history)})", expanded=False):
        if not ops_history:
            st.caption("No ops cycle history yet.")
        for record in ops_history:
            with st.container(border=True):
                st.markdown(
                    f"**{record['scope']}**  \n`{record['created_at'][:19]}`  \n"
                    f"requested_by=`{record['requested_by']}` actor_count=`{record['actor_count']}`"
                )
                st.caption(
                    f"notifications={record['total_notifications']} "
                    f"digests={record['digests_created']} benchmarks={record['benchmarks_exported']}"
                )
                for result in record["results"]:
                    st.write(
                        f"{result['actor_id']}: notifications={result['notification_count']} "
                        f"escalations={result['escalation_count']} open_runs={result['open_runs']}"
                    )


def render_create_panel() -> None:
    st.subheader("Launch")
    with st.form("create_run_form"):
        question = st.text_area("Decision Question", height=110)
        reviewer_id = st.text_input("Reviewer ID", value="reviewer-1")
        priority = st.selectbox("Priority", ["normal", "high", "urgent", "low"], index=0)
        due_enabled = st.checkbox("Set Review Deadline", value=False)
        due_at = None
        if due_enabled:
            due_cols = st.columns(2)
            due_date = due_cols[0].date_input("Due Date")
            due_time = due_cols[1].time_input("Due Time", value=time(18, 0))
            due_at = datetime.combine(due_date, due_time).isoformat()
        st.caption("Use a tight question that can be answered from a bounded source pack.")

        source_count = st.session_state["create_source_count"]
        sources: list[dict[str, str]] = []
        for index in range(source_count):
            st.markdown(f"**Source {index + 1}**")
            source_cols = st.columns([1.2, 1.4, 3.4])
            source_type = source_cols[0].selectbox(
                "Type",
                ["text", "url", "pdf"],
                key=f"source_type_{index}",
            )
            label = source_cols[1].text_input("Label", key=f"source_label_{index}")
            content = source_cols[2].text_area("Content / URL / Path", key=f"source_content_{index}", height=90)
            if content.strip():
                sources.append({"type": source_type, "label": label or None, "content": content})

        actions = st.columns([1.2, 1.2, 3])
        add_more = actions[0].form_submit_button("Add Source")
        create_run = actions[1].form_submit_button("Create Run", type="primary")

    if add_more:
        st.session_state["create_source_count"] += 1
        st.rerun()

    if create_run:
        if not question.strip():
            st.error("Question is required.")
            return
        if not sources:
            st.error("Add at least one source.")
            return
        try:
            created = api_post(
                "/runs",
                {
                    "question": question,
                    "reviewer_id": reviewer_id,
                    "priority": priority,
                    "due_at": due_at,
                    "sources": sources,
                },
            )
        except Exception as exc:
            st.error(f"Failed to create run: {exc}")
            return
        set_selected_run(created["run_id"])
        st.success(f"Created run {created['run_id']}.")
        st.rerun()


def render_overview(run_id: str) -> dict[str, Any] | None:
    st.subheader("Overview")
    try:
        status = api_get(f"/runs/{run_id}")
    except Exception as exc:
        st.error(f"Failed to load run status: {exc}")
        return None

    cols = st.columns(4)
    cols[0].metric("Status", status["status"])
    cols[1].metric("Current Step", status["current_step"])
    cols[2].metric("Evidence", status["evidence_count"])
    cols[3].metric("Conflicts", status["conflict_count"])
    meta = st.columns(4)
    meta[0].metric("Priority", status.get("priority", "normal"))
    meta[1].metric("Age (h)", status.get("age_hours", 0.0))
    meta[2].metric("Review Stage", status.get("review_stage", "created"))
    meta[3].metric("Overdue", "yes" if status.get("overdue") else "no")
    if status.get("due_at"):
        st.caption(f"Review deadline: {status['due_at'][:19]}")
    st.caption(
        f"provider={status.get('provider_mode')} / {status.get('provider_model')} / "
        f"{status.get('provider_profile')}"
    )

    if status.get("active_job"):
        st.info(
            f"Active job: {status['active_job']['job_type']} / {status['active_job']['status']} "
            f"(attempt {status['active_job']['attempt_count']})"
        )
    if status.get("error"):
        st.error(status["error"])
    return status


def render_review_panel(run_id: str, status: dict[str, Any]) -> None:
    st.subheader("Review Cockpit")
    review_stage = status.get("review_stage", "created")
    actor_id = st.session_state.get("actor_id", "")
    is_owner = actor_id == status.get("owner_id")
    is_reviewer = actor_id == status.get("reviewer_id")
    if review_stage not in {"awaiting_owner_review", "awaiting_reviewer_approval", "reviewer_rejected"}:
        st.info("Run is not currently waiting for review.")
        return

    try:
        payload = api_get(f"/runs/{run_id}/review")
    except Exception as exc:
        st.error(f"Failed to load review payload: {exc}")
        return

    with st.expander("Source Cards", expanded=True):
        st.caption(f"priority={payload.get('priority', 'normal')} due_at={payload.get('due_at') or 'none'}")
        for card in payload["source_cards"]:
            st.markdown(
                f"""
                <div class="card">
                  <div class="eyebrow">{card["reliability_label"]} / {card["source_kind"]}</div>
                  <strong>{card.get("source_title") or card["source_uri"]}</strong><br/>
                  <span class="soft-label">{card["source_uri"]}</span><br/>
                  <span class="soft-label">
                    extractions={card["extraction_count"]},
                    evidence={card["evidence_count"]},
                    conflicts={card["conflict_count"]},
                    locations={card["location_count"]}
                  </span>
                  <div style="margin-top:0.35rem;">{card["reason"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Evidence Lineage", expanded=False):
        for lineage in payload["evidence_lineage"]:
            st.markdown(
                f"""
                <div class="card">
                  <div class="eyebrow">{lineage["evidence_id"]} / {lineage["sub_question_id"]}</div>
                  <strong>{lineage["claim"]}</strong>
                  <div class="soft-label">{lineage["source_uri"]} {f"({lineage['location']})" if lineage.get("location") else ""}</div>
                  <div style="margin-top:0.35rem;">{lineage["raw_extraction_preview"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if is_reviewer and review_stage == "awaiting_reviewer_approval":
        st.info("Reviewer Desk: read the owner submission, then approve or reject.")
        if payload.get("owner_submission_note"):
            st.markdown("### Owner Submission Note")
            st.write(payload["owner_submission_note"])
        decision_note = st.text_area("Reviewer Decision Note", height=110)
        cols = st.columns(2)
        if cols[0].button("Approve Generation", type="primary"):
            try:
                api_post(f"/runs/{run_id}/reviewer-decision", {"approved": True, "decision_note": decision_note})
            except Exception as exc:
                st.error(f"Failed to approve: {exc}")
            else:
                st.success("Reviewer approved the run.")
                st.rerun()
        if cols[1].button("Reject Back To Owner"):
            try:
                api_post(f"/runs/{run_id}/reviewer-decision", {"approved": False, "decision_note": decision_note})
            except Exception as exc:
                st.error(f"Failed to reject: {exc}")
            else:
                st.success("Reviewer returned the run to the owner.")
                st.rerun()
        return

    if not is_owner:
        st.info("Only the assigned owner or reviewer can act on this run from the current actor identity.")
        return

    with st.form("review_submit_form"):
        actions: list[dict[str, Any]] = []
        st.markdown("### Conflict Decisions")
        for card in payload["conflict_cards"]:
            st.markdown(
                f"""
                <div class="card danger-card">
                  <div class="eyebrow">{card["topic_guess"] or "conflict"}</div>
                  <strong>{card["conflict_id"]}</strong>: {card["reason"]}<br/>
                  <span class="soft-label">
                    metric_family={", ".join(card["metric_family"]) or "n/a"} |
                    same_timeframe={card["same_timeframe"]} |
                    quantitative_mismatch={card["quantitative_mismatch"]} |
                    directional_opposition={card["directional_opposition"]}
                  </span>
                  <div style="margin-top:0.45rem;">
                    <strong>{card["item_a"]["id"]}</strong>: {card["item_a"]["claim"]}<br/>
                    <span class="soft-label">{card["item_a"]["source"]["uri"]}</span>
                  </div>
                  <div style="margin-top:0.35rem;">
                    <strong>{card["item_b"]["id"]}</strong>: {card["item_b"]["claim"]}<br/>
                    <span class="soft-label">{card["item_b"]["source"]["uri"]}</span>
                  </div>
                  <div style="margin-top:0.45rem;">
                    <span class="soft-label">
                      Recommendation: {card["review_recommendation"]["suggested_resolution"]}
                      ({card["review_recommendation"]["confidence"]:.2f})
                    </span><br/>
                    {card["review_recommendation"]["rationale"]}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            resolution = st.selectbox(
                f"Resolution for {card['conflict_id']}",
                payload["allowed_conflict_resolutions"],
                index=payload["allowed_conflict_resolutions"].index(card["review_recommendation"]["suggested_resolution"])
                if card["review_recommendation"]["suggested_resolution"] in payload["allowed_conflict_resolutions"]
                else 0,
                key=f"resolution_{card['conflict_id']}",
            )
            rationale = st.text_area(
                f"Rationale for {card['conflict_id']}",
                value=card["review_recommendation"]["rationale"],
                key=f"rationale_{card['conflict_id']}",
                height=80,
            )
            actions.append(
                {
                    "action_type": "resolve_conflict",
                    "target_id": card["conflict_id"],
                    "detail": {"resolution": resolution, "user_rationale": rationale},
                }
            )

        submission_note = st.text_area("Owner Submission Note", height=100)
        submit_to_reviewer = st.form_submit_button("Submit To Reviewer", type="primary")

    if submit_to_reviewer:
        try:
            api_post(
                f"/runs/{run_id}/submit-owner-review",
                {"actions": actions, "submission_note": submission_note},
            )
        except Exception as exc:
            st.error(f"Failed to submit owner review: {exc}")
            return
        st.success("Submitted to reviewer.")
        st.rerun()


def render_memo_panel(run_id: str, status: dict[str, Any]) -> None:
    st.subheader("Memo")
    if not status["has_final_artifact"]:
        st.info("No final artifact yet.")
        return

    try:
        export_payload = api_get(f"/runs/{run_id}/export")
        sections = api_get(f"/runs/{run_id}/sections")
    except Exception as exc:
        st.error(f"Failed to load memo data: {exc}")
        return

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(export_payload["markdown"])
    with right:
        st.markdown("### Sections")
        for section in sections:
            with st.container(border=True):
                st.markdown(f"**{section['title']}**  \n`{section['section_id']}`")
                st.caption(section["support_summary"])
                st.write(
                    f"Mode: `{section['generation_mode']}` | "
                    f"Citation issues: `{section['citation_issue_count']}`"
                )
                if st.button("Regenerate Section", key=f"regen_{section['section_id']}"):
                    try:
                        api_post(f"/runs/{run_id}/sections/{section['section_id']}/regenerate")
                    except Exception as exc:
                        st.error(f"Regeneration failed: {exc}")
                    else:
                        st.success(f"Regenerated {section['section_id']}.")
                        st.rerun()


def render_quality_panel(run_id: str, status: dict[str, Any]) -> None:
    st.subheader("Quality")
    st.markdown("### Lifecycle Summary")
    try:
        lifecycle = api_get(f"/runs/{run_id}/lifecycle-summary")
    except Exception as exc:
        st.caption(f"Lifecycle summary unavailable: {exc}")
        lifecycle = None

    if lifecycle:
        lifecycle_cols = st.columns(5)
        lifecycle_cols[0].metric("Priority", lifecycle["priority"])
        lifecycle_cols[1].metric("Current Blocker", lifecycle["current_blocker"])
        lifecycle_cols[2].metric("Review Rounds", lifecycle["owner_review_rounds"])
        lifecycle_cols[3].metric("Owner Wait (h)", lifecycle["owner_wait_hours"])
        lifecycle_cols[4].metric("Reviewer Wait (h)", lifecycle["reviewer_wait_hours"])
        if lifecycle.get("latest_submission_note") or lifecycle.get("latest_decision_note"):
            st.caption(
                f"latest submission: {lifecycle.get('latest_submission_note') or 'none'} | "
                f"latest decision: {lifecycle.get('latest_decision_note') or 'none'}"
            )

    st.markdown("### Provider Diagnostics")
    try:
        diagnostics_summary = api_get(f"/runs/{run_id}/diagnostics/summary")
    except Exception as exc:
        st.caption(f"Diagnostics summary unavailable: {exc}")
        diagnostics_summary = None

    if diagnostics_summary:
        diag_cols = st.columns(5)
        diag_cols[0].metric("Health", diagnostics_summary["health"])
        diag_cols[1].metric("Completed Calls", diagnostics_summary["completed_calls"])
        diag_cols[2].metric("Fallback Rate", f"{diagnostics_summary['fallback_rate']}%")
        diag_cols[3].metric("Error Rate", f"{diagnostics_summary['error_rate']}%")
        diag_cols[4].metric("Avg Call", f"{diagnostics_summary['avg_duration_ms']} ms")
        if diagnostics_summary.get("slowest_call"):
            slowest = diagnostics_summary["slowest_call"]
            st.caption(
                f"slowest: {slowest['stage']}/{slowest['operation']} "
                f"{slowest['duration_ms']} ms | {slowest['detail']}"
            )

    if not status["has_final_artifact"]:
        st.info("No artifact yet.")
        return

    action_cols = st.columns(4)
    if action_cols[0].button("Run Alignment Eval"):
        try:
            api_post(f"/runs/{run_id}/eval/alignment")
        except Exception as exc:
            st.error(f"Alignment eval failed: {exc}")
        else:
            st.success("Alignment eval completed.")
    if action_cols[1].button("Run Reliability Eval"):
        try:
            api_post(f"/runs/{run_id}/eval/reliability")
        except Exception as exc:
            st.error(f"Reliability eval failed: {exc}")
        else:
            st.success("Reliability eval completed.")
    if action_cols[2].button("Run Temporal Eval"):
        try:
            api_post(f"/runs/{run_id}/eval/temporal")
        except Exception as exc:
            st.error(f"Temporal eval failed: {exc}")
        else:
            st.success("Temporal eval completed.")
    if action_cols[3].button("Run Support Matrix"):
        try:
            api_post(f"/runs/{run_id}/eval/support-matrix")
        except Exception as exc:
            st.error(f"Support matrix eval failed: {exc}")
        else:
            st.success("Support matrix eval completed.")

    st.markdown("### Claim Support Matrix")
    try:
        support_matrix = api_get(f"/runs/{run_id}/support-matrix")
    except Exception as exc:
        st.caption(f"Support matrix unavailable: {exc}")
        support_matrix = None
    if support_matrix:
        support_cols = st.columns(5)
        support_cols[0].metric("Avg Support", support_matrix["avg_support_score"])
        support_cols[1].metric("Strong", support_matrix["strong_count"])
        support_cols[2].metric("Partial", support_matrix["partial_count"])
        support_cols[3].metric("Weak", support_matrix["weak_count"])
        support_cols[4].metric("Unsupported", support_matrix["unsupported_count"])
        for row in support_matrix["rows"]:
            with st.expander(f"{row['support_label']} • {row['claim'][:96]}", expanded=False):
                st.write(f"score=`{row['support_score']}` citations=`{', '.join(row['citation_ids'])}`")
                st.write(f"sources=`{row['source_count']}` evidence=`{row['evidence_count']}`")
                if row["uncertainty_factors"]:
                    for factor in row["uncertainty_factors"]:
                        st.caption(f"- {factor}")

    st.markdown("### Policy Checks")
    try:
        policy_checks = api_get(f"/runs/{run_id}/policy-checks")
    except Exception as exc:
        st.caption(f"Policy checks unavailable: {exc}")
        policy_checks = None
    if policy_checks:
        policy_cols = st.columns(5)
        policy_cols[0].metric("Overall", policy_checks["overall_status"])
        policy_cols[1].metric("Pass", policy_checks["pass_count"])
        policy_cols[2].metric("Warn", policy_checks["warn_count"])
        policy_cols[3].metric("Fail", policy_checks["fail_count"])
        policy_cols[4].metric("Skipped", policy_checks["skipped_count"])
        for check in policy_checks["checks"]:
            st.markdown(
                f"**{check['title']}** `{check['status']}`  \n"
                f"{check['detail']}"
            )

    st.markdown("### Evidence Gaps")
    try:
        gap_report = api_get(f"/runs/{run_id}/evidence-gaps")
    except Exception as exc:
        st.caption(f"Evidence gap report unavailable: {exc}")
        gap_report = None
    if gap_report:
        gap_cols = st.columns(3)
        gap_cols[0].metric("Total Gaps", gap_report["total_gaps"])
        gap_cols[1].metric("Critical", gap_report["critical_gaps"])
        gap_cols[2].metric("Warnings", gap_report["warning_gaps"])
        for gap in gap_report["gaps"]:
            with st.expander(f"{gap['severity']} • {gap['title']}", expanded=False):
                st.write(gap["detail"])
                st.caption(gap["recommended_action"])

    try:
        evals = api_get(f"/runs/{run_id}/evals")
    except Exception as exc:
        st.error(f"Failed to load evals: {exc}")
        evals = []

    if evals:
        for record in evals:
            with st.expander(f"{record['eval_type']} • {record['created_at'][:19]}", expanded=False):
                st.json(record["result"])
    else:
        st.info("No eval results yet.")

    st.markdown("### Compare Latest")
    try:
        comparison = api_get(f"/runs/{run_id}/compare/latest")
    except Exception as exc:
        st.caption(f"Compare unavailable: {exc}")
        return

    st.metric("Changed Sections", comparison["changed_section_count"])
    st.write(
        f"Added citations: {', '.join(comparison['citation_diff']['added']) or 'none'} | "
        f"Removed citations: {', '.join(comparison['citation_diff']['removed']) or 'none'}"
    )
    for section in comparison["changed_sections"]:
        with st.expander(f"{section['section_id']} • {section['title']}"):
            st.text(section["line_diff"] or "No line diff available.")

    st.markdown("### Audit Timeline")
    try:
        timeline = api_get(f"/runs/{run_id}/timeline")
    except Exception as exc:
        st.caption(f"Timeline unavailable: {exc}")
        return

    for event in timeline:
        st.markdown(
            f"""
            <div class="card">
              <div class="eyebrow">{event["event_type"]}</div>
              <strong>{event["actor_id"]}</strong> • <span class="soft-label">{event["created_at"][:19]}</span>
              <div style="margin-top:0.35rem;">{json.dumps(event["payload"], ensure_ascii=False)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_interview_panel(run_id: str | None) -> None:
    st.subheader("Interview Mode")
    actions = st.columns([1.2, 1.3, 3])
    if actions[0].button("Run Prompt Suite"):
        try:
            api_post("/evals/prompt-suite")
        except Exception as exc:
            st.error(f"Prompt suite failed: {exc}")
        else:
            st.success("Prompt suite completed.")
            st.rerun()
    if actions[1].button("Export Demo Bundle"):
        try:
            api_post("/interview/demo-bundle/export")
        except Exception as exc:
            st.error(f"Demo bundle export failed: {exc}")
        else:
            st.success("Demo bundle exported.")
            st.rerun()

    try:
        prompt_history = api_get("/evals/prompt-suite/history")
    except Exception:
        prompt_history = []
    try:
        bundle_history = api_get("/interview/demo-bundle/history")
    except Exception:
        bundle_history = []

    if run_id:
        st.markdown("### Selected Run Technical Trace")
        cols = st.columns([1, 1])
        with cols[0]:
            with st.expander("Retrieval Report", expanded=True):
                try:
                    retrieval = api_get(f"/runs/{run_id}/retrieval-report")
                except Exception as exc:
                    st.caption(f"Retrieval report unavailable: {exc}")
                else:
                    st.metric("Chunks", retrieval["chunk_count"])
                    st.metric("Selected", retrieval["selected_chunk_count"])
                    st.caption(f"mode={retrieval['mode']} fallback={retrieval['fallback_used']}")
                    st.write(f"promoted evidence: `{', '.join(retrieval['promoted_evidence_ids']) or 'none'}`")
                    for subquestion_id, candidates in retrieval["candidates_by_subquestion"].items():
                        st.markdown(f"**{subquestion_id}**")
                        for candidate in candidates[:5]:
                            st.caption(
                                f"{candidate['chunk_id']} score={candidate['final_score']} "
                                f"selected={candidate['selected']} | {candidate['reason']}"
                            )
        with cols[1]:
            with st.expander("Agent Graph Trace", expanded=True):
                try:
                    graph = api_get(f"/runs/{run_id}/graph-trace")
                except Exception as exc:
                    st.caption(f"Graph trace unavailable: {exc}")
                else:
                    for node in graph:
                        st.markdown(
                            f"**{node['label']}** `{node['status']}`  \n"
                            f"{node['output_summary']}  \n"
                            f"fallback=`{node['fallback_used']}` duration=`{node['duration_ms']}`"
                        )
        with st.expander("Institutional Memory Suggestions", expanded=False):
            try:
                memory = api_get(f"/runs/{run_id}/memory-suggestions")
            except Exception as exc:
                st.caption(f"Memory suggestions unavailable: {exc}")
                memory = []
            if not memory:
                st.caption("No memory suggestions for this run yet.")
            for item in memory:
                st.markdown(
                    f"**{item['type']}** confidence=`{item['confidence']}`  \n"
                    f"{item['rationale']}"
                )
        with st.expander("Evidence Graph", expanded=False):
            try:
                graph = api_get(f"/runs/{run_id}/evidence-graph")
            except Exception as exc:
                st.caption(f"Evidence graph unavailable: {exc}")
            else:
                st.json(graph["summary"])
                st.caption(f"nodes={len(graph['nodes'])} edges={len(graph['edges'])}")
                for edge in graph["edges"][:20]:
                    st.caption(f"{edge['source_id']} --{edge['edge_type']}--> {edge['target_id']}")
        with st.expander("Policy-as-Code Guardrails", expanded=False):
            try:
                policy_checks = api_get(f"/runs/{run_id}/policy-checks")
            except Exception as exc:
                st.caption(f"Policy checks unavailable: {exc}")
            else:
                st.metric("Overall", policy_checks["overall_status"])
                for check in policy_checks["checks"]:
                    st.write(f"{check['policy_id']}: `{check['status']}` - {check['detail']}")

    st.markdown("### Prompt Quality History")
    if not prompt_history:
        st.caption("No prompt suite runs yet.")
    for suite in prompt_history[:5]:
        with st.container(border=True):
            st.markdown(
                f"**{suite['provider_model']} / {suite['provider_profile']}**  \n"
                f"`{suite['created_at'][:19]}`"
            )
            for summary in suite["summaries"]:
                st.write(
                    f"{summary['prompt_name']}: pass={summary['pass_rate']}% "
                    f"parse={summary['parse_success_rate']}% latency={summary['avg_latency_ms']}ms"
                )

    st.markdown("### Demo Bundle History")
    if not bundle_history:
        st.caption("No demo bundles exported yet.")
    for bundle in bundle_history[:5]:
        with st.expander(f"{bundle['title']} • {bundle['created_at'][:19]}", expanded=False):
            st.markdown(bundle["markdown"])


def main() -> None:
    st.set_page_config(page_title="Dossier Agent", page_icon="DA", layout="wide")
    ensure_state()
    inject_styles()
    render_header()

    sidebar = st.sidebar
    sidebar.header("Control")
    actor_id = sidebar.text_input("Actor ID", value=st.session_state.get("actor_id") or "owner-1")
    st.session_state["actor_id"] = actor_id.strip() or "owner-1"
    if sidebar.button("Refresh"):
        st.rerun()
    run_id = sidebar.text_input("Selected Run ID", value=st.session_state.get("selected_run_id") or "")
    if run_id.strip():
        set_selected_run(run_id.strip())

    tabs = st.tabs(["Launch", "Queue", "Portfolio", "Runs", "Review", "Memo", "Quality", "Interview"])
    with tabs[0]:
        render_create_panel()
    with tabs[1]:
        render_queue_panel()
    with tabs[2]:
        render_portfolio_panel()
    with tabs[3]:
        render_runs_panel()

    selected_run_id = st.session_state.get("selected_run_id")
    if not selected_run_id:
        for tab in tabs[4:7]:
            with tab:
                st.info("Select or create a run first.")
        with tabs[7]:
            render_interview_panel(None)
        return

    status = render_overview(selected_run_id)
    if status is None:
        return

    with tabs[4]:
        render_review_panel(selected_run_id, status)
    with tabs[5]:
        render_memo_panel(selected_run_id, status)
    with tabs[6]:
        render_quality_panel(selected_run_id, status)
    with tabs[7]:
        render_interview_panel(selected_run_id)


if __name__ == "__main__":
    main()
